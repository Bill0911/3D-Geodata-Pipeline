"""
preprocessing/gaussianStrategy.py
==================================
Preprocessing strategy for Gaussian Splatting point clouds (.lcc).

Gaussian splat centers don't sit ON surfaces — they float NEAR surfaces
in a volumetric distribution. The XGRIDS LCC format encodes each splat's
scale (3 × uint16) and rotation (packed uint32 quaternion), which the
loader decodes into per-splat "covariance normals" (the thinnest Gaussian
axis). Those normals capture the splat's orientation but reflect the
view-optimal render, not always the true surface — which is why the raw
alignment histogram shows a heavy "bathtub" of mid-angle normals.

Pipeline:
    1. Load via file_loader.load_gaussian_cloud() — returns (pcd, opacities, flatness)
    2. Opacity filter (remove transparent filler)
    3. Center at origin
    4. Adaptive flatness loop (NEW):
         a. Apply flatness_max filter
         b. Two-pass voxel downsample
         c. Statistical outlier removal
         d. Re-estimate PCA normals on the filtered subset
         e. Measure aligned_frac
         f. Tighten flatness_max until target hit or point floor violated
    5. Bilateral normal smoothing (optional, gated)
    6. Manhattan snap (optional, gated — axis-aligned indoor scans only)
    7. Orient normals tangent-consistent for downstream sign-sensitive stages
    8. Save outputs
"""

import numpy as np
import open3d as o3d

from .base import (
    PreprocessingStrategy,
    detect_vertical_axis,
    compute_aligned_fraction,
    bilateral_normal_smoothing,
    manhattan_snap_normals,
)
from .config import PreprocessingConfig
from .file_loader import load_gaussian_cloud


class GaussianPreprocessingStrategy(PreprocessingStrategy):
    """Preprocessing strategy for Gaussian Splatting clouds."""

    def __init__(self, config: PreprocessingConfig = None):
        super().__init__(config or PreprocessingConfig.gaussian_defaults())

    def preprocess(self, file_path: str) -> str:
        cfg = self.config

        print("=" * 60)
        print("GAUSSIAN PREPROCESSING PIPELINE")
        print("=" * 60)

        # ── Step 1: Load .lcc with opacity + flatness ──
        print("\n[1/7] LOADING GAUSSIAN CLOUD (.lcc — ALL LODs)...")
        pcd, opacities, flatness = load_gaussian_cloud(file_path)
        n_raw = len(pcd.points)
        print(f"INITIAL GAUSSIAN CLOUD HAS {n_raw:,} SPLATS (all LODs combined).")

        # ── Step 2: Opacity filter ──
        # Low-opacity splats are volumetric filler created by the 3DGS
        # optimizer to explain semi-transparent regions, view-dependent
        # reflections, and gaps. They don't represent solid geometry.
        print(f"\n[2/7] OPACITY FILTERING (threshold={cfg.min_opacity})...")
        opacity_mask = opacities >= cfg.min_opacity
        n_kept = int(opacity_mask.sum())
        n_removed_opacity = n_raw - n_kept
        print(f"  KEPT: {n_kept:,} / {n_raw:,} splats")
        print(f"  REMOVED: {n_removed_opacity:,} transparent filler splats")

        keep_idx = np.where(opacity_mask)[0]
        pcd = pcd.select_by_index(keep_idx)
        if flatness is not None:
            flatness = flatness[keep_idx]

        # ── Step 3: Center ──
        print(f"\n[3/7] CENTERING...")
        pcd = self._center_cloud(pcd)
        v_axis = detect_vertical_axis(np.asarray(pcd.points))
        axis_name = "XYZ"[v_axis]
        print(f"  Vertical axis detected: {axis_name} (axis {v_axis})")

        # ── Step 4: Adaptive flatness loop ──
        # Replaces the old hardcoded flatness filter + splat-normal fast-path.
        # Iteratively tightens the flatness threshold and re-estimates PCA
        # normals until aligned_frac reaches target or point floor is hit.
        if flatness is not None:
            print(f"\n[4/7] ADAPTIVE FLATNESS LOOP "
                  f"(target {cfg.target_aligned_frac*100:.0f}% aligned, "
                  f"floor {cfg.min_point_floor:,} points)...")
            pcd = self._adaptive_flatness_loop(pcd, flatness, v_axis)
        else:
            print(f"\n[4/7] FLATNESS UNAVAILABLE — falling back to fixed "
                  f"downsample + PCA pipeline...")
            pcd = self._fallback_pipeline(pcd)

        # ── Step 5: Bilateral normal smoothing ──
        if cfg.bilateral_smoothing:
            print(f"\n[5/7] BILATERAL NORMAL SMOOTHING "
                  f"({cfg.bilateral_iterations} iter, "
                  f"{cfg.bilateral_angle_deg}° consensus)...")
            radius = cfg.voxel_size * cfg.normal_radius_multiplier
            pcd = bilateral_normal_smoothing(
                pcd,
                radius=radius,
                iterations=cfg.bilateral_iterations,
                angle_deg=cfg.bilateral_angle_deg,
                max_nn=cfg.normal_max_nn,
            )
            self._report_alignment(pcd, v_axis, label="post-bilateral")

        # ── Step 6: Manhattan snap ──
        if cfg.manhattan_snap:
            print(f"\n[6/7] MANHATTAN SNAP "
                  f"(tolerance {cfg.manhattan_tolerance_deg}°)...")
            pcd = manhattan_snap_normals(
                pcd, v_axis, tolerance_deg=cfg.manhattan_tolerance_deg,
            )
            self._report_alignment(pcd, v_axis, label="post-manhattan")

        # ── Step 7: Save ──
        # Orient consistently before save so downstream stages that care
        # about normal sign have a clean signal.
        pcd.orient_normals_consistent_tangent_plane(k=15)

        print(f"\n[7/7] SAVING OUTPUTS...")
        pcd_path = self._save_outputs(file_path, pcd)

        # ── Summary ──
        print("\n" + "=" * 60)
        print("GAUSSIAN PREPROCESSING COMPLETED")
        print("=" * 60)
        print(f"  Raw splats:             {n_raw:,}")
        print(f"  After opacity filter:   {n_kept:,}  "
              f"(removed {n_removed_opacity:,} filler)")
        print(f"  Final points:           {len(pcd.points):,}")
        print(f"  Output: {pcd_path}")

        return pcd_path

    # ─────────────────────────────────────────────────────────────
    #  ADAPTIVE FLATNESS LOOP
    # ─────────────────────────────────────────────────────────────

    def _adaptive_flatness_loop(
        self,
        pcd: o3d.geometry.PointCloud,
        flatness: np.ndarray,
        v_axis: int,
    ) -> o3d.geometry.PointCloud:
        """Tighten the flatness threshold until alignment target is met.

        Each iteration runs the full flatness → downsample → SOR → PCA
        normal estimation pipeline so the reported aligned_frac reflects
        what downstream stages will actually see. Tangent-plane orientation
        is deferred to the final step because |n·v| is sign-invariant.
        """
        cfg = self.config

        target = cfg.target_aligned_frac
        floor = cfg.min_point_floor
        flatness_max = cfg.flatness_max_initial
        step = cfg.flatness_step
        min_flatness = cfg.flatness_max_min

        best = None
        iteration = 0

        while flatness_max >= min_flatness - 1e-9:
            iteration += 1
            pcd_iter = self._run_single_iteration(pcd, flatness, flatness_max)
            n_final = len(pcd_iter.points)

            if n_final == 0:
                print(f"  [iter {iteration}] flatness_max={flatness_max:.3f} "
                      f"→ 0 points remained, skipping")
                flatness_max -= step
                continue

            normals = np.asarray(pcd_iter.normals)
            metrics = compute_aligned_fraction(normals, v_axis)
            aligned_frac = metrics["aligned_frac"]

            print(f"  [iter {iteration}] flatness_max={flatness_max:.3f}  "
                  f"points={n_final:,}  "
                  f"aligned={aligned_frac*100:.1f}%  "
                  f"(wall {metrics['n_vertical']/n_final*100:.1f}% / "
                  f"h-v {metrics['n_horizontal']/n_final*100:.1f}%)")

            # Decision tree
            if n_final < floor:
                if best is not None:
                    print(f"     Point floor violated ({n_final:,} < {floor:,}) "
                          f"— reverting to previous best "
                          f"(flatness_max={best['flatness_max']:.3f}, "
                          f"{best['aligned_frac']*100:.1f}% aligned).")
                    break
                else:
                    print(f"     Point floor violated with no prior best — "
                          f"accepting as best-effort.")
                    best = {
                        "pcd": pcd_iter,
                        "aligned_frac": aligned_frac,
                        "flatness_max": flatness_max,
                        "n_points": n_final,
                    }
                    break

            # Accept this iteration as the new best
            best = {
                "pcd": pcd_iter,
                "aligned_frac": aligned_frac,
                "flatness_max": flatness_max,
                "n_points": n_final,
            }

            if aligned_frac >= target:
                print(f"     ✓ Target reached at flatness_max={flatness_max:.3f}")
                break

            flatness_max -= step

        if best is None:
            # Threshold range exhausted without any accepted iteration —
            # should only happen if cfg is misconfigured.
            print(f"  WARNING: adaptive loop produced no viable result. "
                  f"Returning input cloud unchanged.")
            return pcd

        print(f"\n  ADAPTIVE LOOP SETTLED: flatness_max={best['flatness_max']:.3f}, "
              f"points={best['n_points']:,}, "
              f"aligned={best['aligned_frac']*100:.1f}%")
        return best["pcd"]

    def _run_single_iteration(
        self,
        pcd: o3d.geometry.PointCloud,
        flatness: np.ndarray,
        flatness_max: float,
    ) -> o3d.geometry.PointCloud:
        """One iteration of: flatness filter → downsample → SOR → PCA normals.

        Returns a fresh PointCloud whose normals are estimated via PCA on
        the filtered subset. Sign consistency is NOT enforced here — the
        caller orients the final winner at the end of the pipeline.
        """
        cfg = self.config

        # 1. Flatness filter
        keep_idx = np.where(flatness < flatness_max)[0]
        sub = pcd.select_by_index(keep_idx)
        # Splat-derived normals no longer relevant after the subset shifts —
        # strip them so voxel_down_sample doesn't average stale normals into
        # the downsampled points.
        sub.normals = o3d.utility.Vector3dVector()

        # 2. Two-pass voxel downsample
        if cfg.coarse_voxel_size is not None:
            sub = sub.voxel_down_sample(voxel_size=cfg.coarse_voxel_size)
        sub = sub.voxel_down_sample(voxel_size=cfg.voxel_size)

        if len(sub.points) == 0:
            return sub

        # 3. Statistical outlier removal
        sub, _ = sub.remove_statistical_outlier(
            nb_neighbors=cfg.nb_neighbors,
            std_ratio=cfg.std_multiplier,
        )

        if len(sub.points) == 0:
            return sub

        # 4. PCA normal estimation on the filtered subset
        radius = cfg.voxel_size * cfg.normal_radius_multiplier
        sub.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius, max_nn=cfg.normal_max_nn,
            ),
            fast_normal_computation=True,
        )

        return sub

    # ─────────────────────────────────────────────────────────────
    #  FALLBACK (no flatness metadata available)
    # ─────────────────────────────────────────────────────────────

    def _fallback_pipeline(
        self, pcd: o3d.geometry.PointCloud,
    ) -> o3d.geometry.PointCloud:
        """Non-adaptive pipeline used when flatness metadata is missing."""
        cfg = self.config

        if cfg.coarse_voxel_size is not None:
            pcd = pcd.voxel_down_sample(voxel_size=cfg.coarse_voxel_size)
        pcd = pcd.voxel_down_sample(voxel_size=cfg.voxel_size)
        pcd = self._statistical_outlier_removal(pcd)
        pcd = self._estimate_normals(pcd)
        return pcd

    # ─────────────────────────────────────────────────────────────
    #  DIAGNOSTICS
    # ─────────────────────────────────────────────────────────────

    def _report_alignment(
        self,
        pcd: o3d.geometry.PointCloud,
        v_axis: int,
        label: str,
    ) -> None:
        normals = np.asarray(pcd.normals)
        n = len(normals)
        if n == 0:
            return
        metrics = compute_aligned_fraction(normals, v_axis)
        print(f"  [{label}] aligned={metrics['aligned_frac']*100:.1f}%  "
              f"(wall {metrics['n_vertical']/n*100:.1f}% / "
              f"h-v {metrics['n_horizontal']/n*100:.1f}%)")
