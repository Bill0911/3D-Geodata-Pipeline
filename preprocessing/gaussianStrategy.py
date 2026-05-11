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
    _ui,
)
from .config import PreprocessingConfig
from .file_loader import load_gaussian_cloud


class GaussianPreprocessingStrategy(PreprocessingStrategy):
    """Preprocessing strategy for Gaussian Splatting clouds."""

    def __init__(self, config: PreprocessingConfig = None):
        super().__init__(config or PreprocessingConfig.gaussian_defaults())

    def preprocess(self, file_path: str, output_path: str | None = None) -> str:
        cfg = self.config

        # Load .lcc with opacity + flatness
        pcd, opacities, flatness = load_gaussian_cloud(file_path)
        n_raw = len(pcd.points)
        _ui(f"Loaded Gaussian cloud: {n_raw:,} splats (all LODs)")

        # Opacity filter — strip volumetric/transparent filler.
        opacity_mask = opacities >= cfg.min_opacity
        n_kept = int(opacity_mask.sum())
        n_removed_opacity = n_raw - n_kept
        _ui(f"Opacity filter (≥{cfg.min_opacity}): kept {n_kept:,} · "
            f"removed {n_removed_opacity:,} filler")

        keep_idx = np.where(opacity_mask)[0]
        pcd = pcd.select_by_index(keep_idx)
        if flatness is not None:
            flatness = flatness[keep_idx]

        pcd = self._center_cloud(pcd)
        v_axis = detect_vertical_axis(np.asarray(pcd.points))
        axis_name = "XYZ"[v_axis]
        _ui(f"Centered · vertical axis: {axis_name}")

        # Adaptive flatness loop iteratively tightens flatness_max and
        # re-estimates PCA normals until aligned_frac reaches target.
        if flatness is not None:
            pcd = self._adaptive_flatness_loop(pcd, flatness, v_axis)
        else:
            _ui("Flatness unavailable — running fallback downsample + PCA")
            pcd = self._fallback_pipeline(pcd)

        # Normal consistency filter — drops splats whose normals disagree
        # with their neighborhood. Applied *before* bilateral smoothing so
        # genuinely incoherent points are removed rather than averaged into
        # the consensus (which would smooth bad normals into looking valid).
        pcd = self._normal_consistency_filter(pcd)
        self._report_alignment(pcd, v_axis, label="consistency")

        # Bilateral normal smoothing (optional)
        if cfg.bilateral_smoothing:
            radius = cfg.voxel_size * cfg.normal_radius_multiplier
            pcd = bilateral_normal_smoothing(
                pcd,
                radius=radius,
                iterations=cfg.bilateral_iterations,
                angle_deg=cfg.bilateral_angle_deg,
                max_nn=cfg.normal_max_nn,
            )
            self._report_alignment(pcd, v_axis, label="bilateral")

        # Manhattan snap (optional)
        if cfg.manhattan_snap:
            pcd = manhattan_snap_normals(
                pcd, v_axis, tolerance_deg=cfg.manhattan_tolerance_deg,
            )
            self._report_alignment(pcd, v_axis, label="manhattan")

        # Orient consistently before save so downstream sign-sensitive
        # stages get a clean signal.
        pcd.orient_normals_consistent_tangent_plane(k=15)

        pcd_path = self._save_outputs(file_path, pcd, output_path=output_path)
        _ui(f"Final: {len(pcd.points):,} points "
            f"(kept {100 * len(pcd.points) / max(n_raw, 1):.1f}% of raw)")
        return pcd_path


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
                flatness_max -= step
                continue

            normals = np.asarray(pcd_iter.normals)
            metrics = compute_aligned_fraction(normals, v_axis)
            aligned_frac = metrics["aligned_frac"]

            candidate = {
                "pcd": pcd_iter,
                "aligned_frac": aligned_frac,
                "flatness_max": flatness_max,
                "n_points": n_final,
            }

            if n_final < floor:
                # Point floor violated — fall back to the best prior result;
                # accept the under-floor candidate only if nothing better exists.
                if best is None:
                    best = candidate
                break

            # Track the highest aligned_frac across all viable iterations
            # rather than the latest one. Tightening flatness usually helps,
            # but can occasionally regress (e.g. when the surviving subset
            # loses a structural surface) — without this, a regressed final
            # iteration would silently win.
            if best is None or aligned_frac > best["aligned_frac"]:
                best = candidate

            if aligned_frac >= target:
                break

            flatness_max -= step

        if best is None:
            _ui("Adaptive flatness: no viable result — returning input unchanged")
            return pcd

        _ui(f"Adaptive flatness: flatness_max={best['flatness_max']:.3f} · "
            f"{best['n_points']:,} pts · "
            f"{best['aligned_frac']*100:.1f}% aligned ({iteration} iters)")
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


    #  FALLBACK (no flatness metadata available)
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


    #  DIAGNOSTICS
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
        _ui(f"After {label}: {metrics['aligned_frac']*100:.1f}% aligned "
            f"(walls {metrics['n_vertical']/n*100:.1f}% · "
            f"floor/ceil {metrics['n_horizontal']/n*100:.1f}%)")
