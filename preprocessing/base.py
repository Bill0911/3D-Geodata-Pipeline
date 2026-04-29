"""
Abstract base class for preprocessing strategies.

Contains the shared code that was previously duplicated between
preprocessing.py (LiDAR) and gaussian_preprocessing.py (Gaussian):

"""

import open3d as o3d
import numpy as np
import time
import os
from abc import ABC, abstractmethod
from tqdm import tqdm
from scipy.spatial import cKDTree

from .config import PreprocessingConfig


# Reporter plumbing — lines prefixed with _UI_MARKER are surfaced as rich
# bullets by pipeline_ui.Reporter; everything else is captured to the log.
_UI_MARKER = "\x1eUI\x1e"


def _ui(msg: str) -> None:
    print(f"{_UI_MARKER}{msg}", flush=True)


#  MODULE-LEVEL NORMAL HELPERS
#  Shared between preprocessing strategies and evaluate.py so every
#  subsystem computes alignment the same way.

VERTICAL_THRESHOLD = 0.15    # |n·v| ≤ this → wall-like normal
HORIZONTAL_THRESHOLD = 0.85  # |n·v| ≥ this → floor/ceiling-like normal


def detect_vertical_axis(points: np.ndarray) -> int:
    """Return axis index (0=X, 1=Y, 2=Z) with the smallest spatial range.

    Indoor scans span farther horizontally than vertically, so the axis of
    smallest extent is the vertical one. Downstream stages (RANSAC,
    storey detection, evaluation) share this convention.
    """
    ranges = points.max(axis=0) - points.min(axis=0)
    return int(np.argmin(ranges))


def compute_aligned_fraction(
    normals: np.ndarray,
    v_axis: int,
    vertical_threshold: float = VERTICAL_THRESHOLD,
    horizontal_threshold: float = HORIZONTAL_THRESHOLD,
) -> dict:
    """Compute the fraction of normals aligned with walls or floor/ceilings.

    Parameters
    ----------
    normals : (N, 3) array of unit normals.
    v_axis : vertical-axis index from detect_vertical_axis().

    Returns
    -------
    dict with keys:
        aligned_frac : (n_vertical + n_horizontal) / n_total
        n_vertical   : count of wall-like normals (|n·v| ≤ vertical_threshold)
        n_horizontal : count of floor/ceiling-like normals (|n·v| ≥ horizontal_threshold)
        n_total      : total normals
    """
    n_total = len(normals)
    if n_total == 0:
        return {"aligned_frac": 0.0, "n_vertical": 0,
                "n_horizontal": 0, "n_total": 0}

    alignment = np.abs(normals[:, v_axis])
    n_horizontal = int(np.sum(alignment >= horizontal_threshold))
    n_vertical = int(np.sum(alignment <= vertical_threshold))
    aligned_frac = (n_horizontal + n_vertical) / n_total

    return {
        "aligned_frac": aligned_frac,
        "n_vertical": n_vertical,
        "n_horizontal": n_horizontal,
        "n_total": n_total,
    }


def compute_median_nn_spacing(
    points: np.ndarray,
    sample_size: int = 50_000,
    k: int = 2,
    rng_seed: int = 0,
) -> float:
    """Estimate the cloud's characteristic point spacing.

    Computes the median nearest-neighbor distance over a random sample
    (the full cloud is too expensive for a kd-tree query at scan scale).
    `k=2` skips the self-match: the second-nearest neighbor IS the
    nearest distinct point.
    """
    n = len(points)
    if n < 2:
        return 0.0

    if n > sample_size:
        rng = np.random.default_rng(rng_seed)
        idx = rng.choice(n, size=sample_size, replace=False)
        sample = points[idx]
    else:
        sample = points

    tree = cKDTree(points)
    dists, _ = tree.query(sample, k=k, workers=-1)
    nn = dists[:, k - 1]  # distance to k-th neighbor (skipping self)
    return float(np.median(nn))


def mad_outlier_mask(
    points: np.ndarray,
    k: int = 16,
    mad_multiplier: float = 3.0,
) -> np.ndarray:
    """Return a boolean inlier mask using MAD-thresholded mean k-NN distance.

    For each point, computes the mean distance to its k nearest neighbors,
    then flags points whose distance exceeds median + mad_multiplier × MAD
    (one-sided — only sparse outliers get dropped, dense regions are fine).
    """
    n = len(points)
    if n <= k:
        return np.ones(n, dtype=bool)

    tree = cKDTree(points)
    dists, _ = tree.query(points, k=k + 1, workers=-1)  # +1 to skip self
    mean_d = dists[:, 1:].mean(axis=1)

    med = np.median(mean_d)
    mad = np.median(np.abs(mean_d - med))
    if mad < 1e-12:
        return np.ones(n, dtype=bool)

    cutoff = med + mad_multiplier * 1.4826 * mad  # 1.4826 → MAD ≈ σ for Gaussian
    return mean_d <= cutoff


def planarity_scores(
    points: np.ndarray,
    radius: float,
    max_nn: int = 30,
    batch_size: int = 50_000,
) -> np.ndarray:
    """Per-point planarity from local PCA eigenvalues.

    Returns an array of planarity scores in [0, 1]:
        planarity = (λ2 - λ1) / λ3      (λ1 ≤ λ2 ≤ λ3)
    Values near 1 → flat surface; near 0 → noisy/edge/volumetric.

    Points with fewer than 4 neighbors get score 0.
    """
    n = len(points)
    if n == 0:
        return np.zeros(0)

    tree = cKDTree(points)
    scores = np.zeros(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        dists, idxs = tree.query(
            points[start:end], k=max_nn,
            distance_upper_bound=radius, workers=-1,
        )
        valid = dists != np.inf
        counts = valid.sum(axis=1)

        for i in range(end - start):
            c = counts[i]
            if c < 4:
                continue
            nbr = points[idxs[i, :c]]
            centered = nbr - nbr.mean(axis=0)
            cov = (centered.T @ centered) / c
            eigvals = np.linalg.eigvalsh(cov)  # ascending
            l1, l2, l3 = eigvals[0], eigvals[1], eigvals[2]
            if l3 < 1e-12:
                continue
            scores[start + i] = (l2 - l1) / l3

    return scores


def bilateral_normal_smoothing(
    pcd: o3d.geometry.PointCloud,
    radius: float,
    iterations: int = 2,
    angle_deg: float = 20.0,
    max_nn: int = 30,
    batch_size: int = 50_000,
) -> o3d.geometry.PointCloud:
    """Pull each normal toward the consensus of its agreeing neighbors.

    For every point, gather normals from neighbors within `radius`. Keep
    only neighbors whose normals align with the point's own normal within
    `angle_deg` (sign-invariant). Replace the point's normal with the
    normalized sign-aligned average of those neighbors.

    Targets the "bathtub" of mid-angle normals in Gaussian scans — points
    surrounded by structural neighbors get snapped toward the structural
    consensus, while isolated non-structural points keep their original.
    """
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals).astype(np.float64).copy()
    n = len(points)

    if n == 0 or iterations <= 0:
        return pcd

    cos_tol = np.cos(np.deg2rad(angle_deg))
    tree = cKDTree(points)
    # Padded normals: index n represents "no neighbor" (zero vector).
    # Shape (n+1, 3) so safe_idx = n returns (0, 0, 0).

    for _ in range(iterations):
        padded = np.vstack([normals, np.zeros((1, 3), dtype=np.float64)])
        new_normals = normals.copy()

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_pts = points[start:end]

            dists, idxs = tree.query(
                batch_pts, k=max_nn,
                distance_upper_bound=radius, workers=-1,
            )
            # Replace out-of-range neighbors with the padding row
            safe_idxs = np.where(dists == np.inf, n, idxs)
            nbr = padded[safe_idxs]                       # (B, k, 3)

            own = normals[start:end, np.newaxis, :]       # (B, 1, 3)
            dots = np.sum(nbr * own, axis=2)              # (B, k)
            valid = (dists != np.inf)

            # Sign-align to own normal before averaging
            signs = np.where(dots >= 0, 1.0, -1.0)
            agree = (np.abs(dots) >= cos_tol) & valid     # (B, k)
            n_agree = agree.sum(axis=1)

            weights = (agree.astype(np.float64) * signs)[:, :, np.newaxis]
            avg = (nbr * weights).sum(axis=1)             # (B, 3)

            lens = np.linalg.norm(avg, axis=1, keepdims=True)
            safe = (lens > 1e-8).flatten()
            normed = np.where(
                safe[:, np.newaxis],
                avg / np.where(lens > 1e-8, lens, 1.0),
                normals[start:end],
            )
            # Keep original normal if too few agreeing neighbors
            enough = n_agree >= 3
            new_normals[start:end] = np.where(
                enough[:, np.newaxis], normed, normals[start:end],
            )

        normals = new_normals

    pcd.normals = o3d.utility.Vector3dVector(normals)
    return pcd


def manhattan_snap_normals(
    pcd: o3d.geometry.PointCloud,
    v_axis: int,
    tolerance_deg: float = 12.0,
) -> o3d.geometry.PointCloud:
    """Snap near-vertical and near-horizontal normals to exact axes.

    Valid only for axis-aligned indoor scans where walls are assumed
    perpendicular to the floor (Manhattan-world assumption). Destructive
    for curved features.

    - Normals within tolerance of pure vertical (|n·v| ≥ cos(tol)) →
      collapsed to the pure vertical axis (sign preserved).
    - Normals within tolerance of pure horizontal (|n·v| ≤ sin(tol)) →
      projected onto the horizontal plane and renormalized.
    """
    normals = np.asarray(pcd.normals).astype(np.float64).copy()
    if len(normals) == 0:
        return pcd

    cos_tol = np.cos(np.deg2rad(tolerance_deg))
    sin_tol = np.sin(np.deg2rad(tolerance_deg))
    alignment = np.abs(normals[:, v_axis])

    # ── Near-vertical: snap to pure axis with original sign ──
    v_mask = alignment >= cos_tol
    if v_mask.any():
        signs = np.sign(normals[v_mask, v_axis])
        # np.sign returns 0 for exact zeros — promote to +1 to avoid null normals
        signs = np.where(signs == 0, 1.0, signs)
        snapped = np.zeros((v_mask.sum(), 3), dtype=np.float64)
        snapped[:, v_axis] = signs
        normals[v_mask] = snapped

    # ── Near-horizontal: zero the vertical component, renormalize ──
    h_mask = alignment <= sin_tol
    if h_mask.any():
        h_normals = normals[h_mask].copy()
        h_normals[:, v_axis] = 0.0
        lens = np.linalg.norm(h_normals, axis=1, keepdims=True)
        safe = (lens > 1e-8).flatten()
        h_normals[safe] = h_normals[safe] / lens[safe]
        normals[h_mask] = h_normals

    n_v = int(v_mask.sum())
    n_h = int(h_mask.sum())
    _ui(f"Manhattan snap: {n_v:,} vertical · {n_h:,} horizontal "
        f"({(n_v + n_h) / len(normals) * 100:.1f}% snapped)")

    pcd.normals = o3d.utility.Vector3dVector(normals)
    return pcd


class PreprocessingStrategy(ABC):
    """
    Abstract preprocessing strategy.

    Output contract (same for ALL strategies):
        - {name}_preprocessed.ply       → cleaned point cloud with normals

    The preprocessed .ply path is returned from preprocess() so that
    downstream stages (RANSAC) can consume it directly.
    """

    def __init__(self, config: PreprocessingConfig = None):
        self.config = config or PreprocessingConfig()

    @abstractmethod
    def preprocess(self, file_path: str) -> str:
        pass


    #  SHARED METHODS — called by both strategies

    def _center_cloud(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        """Translate the point cloud so its center is at the origin."""
        pcd_center = pcd.get_center()
        pcd.translate(-pcd_center)
        return pcd

    def _statistical_outlier_removal(
        self, pcd: o3d.geometry.PointCloud,
    ) -> o3d.geometry.PointCloud:
        filtered_pcd, filtered_idx = pcd.remove_statistical_outlier(
            nb_neighbors=self.config.nb_neighbors,
            std_ratio=self.config.std_multiplier,
        )
        outliers = pcd.select_by_index(filtered_idx, invert=True)
        _ui(f"SOR: removed {len(outliers.points):,} outliers · "
            f"{len(filtered_pcd.points):,} remaining")
        return filtered_pcd

    def _estimate_normals(
        self, pcd: o3d.geometry.PointCloud,
    ) -> o3d.geometry.PointCloud:
        radius = self.config.voxel_size * self.config.normal_radius_multiplier
        max_nn = self.config.normal_max_nn

        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius,
                max_nn=max_nn,
            ),
            fast_normal_computation=True,
        )

        pcd.orient_normals_consistent_tangent_plane(k=15)
        return pcd

    def _normal_consistency_filter(
        self, pcd: o3d.geometry.PointCloud,
    ) -> o3d.geometry.PointCloud:
        radius = self.config.voxel_size * self.config.normal_radius_multiplier
        threshold = self.config.consistency_threshold
        k = self.config.nb_neighbors 

        normals = np.asarray(pcd.normals)
        points = np.asarray(pcd.points)
        n_points = len(points)

        start_time = time.time()

        scipy_tree = cKDTree(points)
        padded_normals = np.vstack([normals, [0.0, 0.0, 0.0]])
        normal_consistency = np.zeros(n_points)

        batch_size = 50000
        # tqdm disabled: it fights with the Reporter's Live spinner.  Progress
        # is summarised via _ui() once the loop completes.
        for i in range(0, n_points, batch_size):
            end_idx = min(i + batch_size, n_points)
            batch_points = points[i:end_idx]

            b_dists, b_idxs = scipy_tree.query(
                batch_points, k=k,
                distance_upper_bound=radius, workers=-1,
            )

            b_idxs[b_dists == np.inf] = n_points
            b_neighbor_normals = padded_normals[b_idxs]
            b_normals_expanded = normals[i:end_idx, np.newaxis, :]

            b_dots = np.abs(np.sum(
                b_neighbor_normals * b_normals_expanded, axis=2
            ))

            b_valid_mask = b_dists != np.inf
            b_dots[~b_valid_mask] = 0.0
            b_counts = np.sum(b_valid_mask, axis=1)

            b_valid_point_mask = b_counts >= 4
            b_counts[b_counts == 0] = 1

            b_consistency = np.zeros(end_idx - i)
            b_consistency[b_valid_point_mask] = (
                np.sum(b_dots[b_valid_point_mask], axis=1)
                / b_counts[b_valid_point_mask]
            )
            normal_consistency[i:end_idx] = b_consistency

        elapsed = time.time() - start_time

        valid_mask = normal_consistency >= threshold
        n_removed = np.sum(~valid_mask)
        filtered_pcd = pcd.select_by_index(np.where(valid_mask)[0])

        _ui(f"Consistency filter: removed {n_removed:,} inconsistent · "
            f"{len(filtered_pcd.points):,} remaining ({elapsed:.1f}s)")

        return filtered_pcd

    def _adaptive_voxel_downsample(
        self, pcd: o3d.geometry.PointCloud,
    ) -> o3d.geometry.PointCloud:
        """Voxel-downsample using a voxel size derived from cloud density.

        Sets `self.config.voxel_size` to the adaptive value so downstream
        radius-dependent steps (normals, planarity) stay in scale.
        """
        cfg = self.config
        points = np.asarray(pcd.points)
        n_in = len(points)

        spacing = compute_median_nn_spacing(points)
        if spacing <= 0:
            _ui("Adaptive voxel: spacing=0, falling back to configured voxel_size")
            voxel = cfg.voxel_size
        else:
            voxel = spacing * cfg.voxel_spacing_multiplier
            cfg.voxel_size = voxel
            _ui(f"Adaptive voxel: spacing={spacing*1000:.1f}mm · "
                f"voxel_size={voxel*1000:.1f}mm "
                f"(× {cfg.voxel_spacing_multiplier})")

        pcd = pcd.voxel_down_sample(voxel_size=voxel)
        _ui(f"Voxel downsample: {n_in:,} → {len(pcd.points):,}")
        return pcd

    def _mad_outlier_removal(
        self, pcd: o3d.geometry.PointCloud,
    ) -> o3d.geometry.PointCloud:
        """Drop sparse outliers using MAD-thresholded mean k-NN distance."""
        cfg = self.config
        points = np.asarray(pcd.points)
        mask = mad_outlier_mask(
            points, k=cfg.nb_neighbors, mad_multiplier=cfg.mad_multiplier,
        )
        keep_idx = np.where(mask)[0]
        n_removed = len(points) - len(keep_idx)
        filtered = pcd.select_by_index(keep_idx)
        _ui(f"MAD-SOR (k={cfg.nb_neighbors}, m={cfg.mad_multiplier}): "
            f"removed {n_removed:,} · {len(filtered.points):,} remaining")
        return filtered

    def _planarity_filter(
        self, pcd: o3d.geometry.PointCloud,
    ) -> o3d.geometry.PointCloud:
        """Drop the bottom `planarity_quantile` of points by local planarity."""
        cfg = self.config
        radius = cfg.voxel_size * cfg.normal_radius_multiplier
        points = np.asarray(pcd.points)

        start = time.time()
        scores = planarity_scores(
            points, radius=radius, max_nn=max(cfg.normal_max_nn, 16),
        )

        # Quantile cutoff over points that have valid scores. Score=0 means
        # too few neighbors → always dropped (matches the legacy filter's
        # sparse-point guard).
        valid = scores > 0
        if not valid.any():
            return pcd
        cutoff = np.quantile(scores[valid], cfg.planarity_quantile)
        mask = scores >= cutoff

        keep_idx = np.where(mask)[0]
        n_removed = len(points) - len(keep_idx)
        filtered = pcd.select_by_index(keep_idx)
        elapsed = time.time() - start
        _ui(f"Planarity filter (q={cfg.planarity_quantile}, "
            f"cutoff={cutoff:.3f}): removed {n_removed:,} · "
            f"{len(filtered.points):,} remaining ({elapsed:.1f}s)")
        return filtered

    def _save_outputs(
        self,
        file_path: str,
        pcd: o3d.geometry.PointCloud,
    ) -> str:
        output_dir = os.path.dirname(file_path)
        output_base = os.path.splitext(os.path.basename(file_path))[0]

        pcd_path = os.path.join(output_dir, f"{output_base}_preprocessed.ply")
        o3d.io.write_point_cloud(pcd_path, pcd)

        _ui(f"Saved: {os.path.basename(pcd_path)}")

        return pcd_path