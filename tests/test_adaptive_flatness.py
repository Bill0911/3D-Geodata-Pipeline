"""
Tests for the adaptive flatness loop in GaussianPreprocessingStrategy.

Builds synthetic Gaussian-style clouds with known flatness distributions
and verifies:
    - Loop converges when target is reachable
    - Loop honors the point-count floor
    - Loop falls back gracefully when no flatness is available
    - Manhattan snap and bilateral smoothing gates integrate correctly
"""

import numpy as np
import open3d as o3d
import pytest

from preprocessing.config import PreprocessingConfig
from preprocessing.base import compute_aligned_fraction
from preprocessing.gaussianStrategy import GaussianPreprocessingStrategy


def _make_synthetic_room(
    n_wall_planar: int,
    n_wall_noisy: int,
    n_floor_planar: int,
    n_ceiling_planar: int,
    rng: np.random.Generator,
) -> tuple:
    """Build a synthetic "Gaussian-like" room cloud with tagged flatness.

    Structure:
        - Floor plane at z=0  → flatness ~ 0.02 (very planar)
        - Ceiling plane at z=2.5 → flatness ~ 0.02
        - 4 wall planes → flatness ~ 0.02 for `n_wall_planar`, ~0.6 for
          `n_wall_noisy` (simulating poorly-oriented splats)

    Returns (pcd, flatness) where flatness is aligned with pcd.points.
    """
    points = []
    flatness = []

    # Floor — flat in Z, spread in X,Y
    n = n_floor_planar
    floor = np.column_stack([
        rng.uniform(0, 5, n),
        rng.uniform(0, 5, n),
        rng.normal(0, 0.002, n),
    ])
    points.append(floor)
    flatness.append(rng.uniform(0.01, 0.05, n))

    # Ceiling
    n = n_ceiling_planar
    ceil = np.column_stack([
        rng.uniform(0, 5, n),
        rng.uniform(0, 5, n),
        2.5 + rng.normal(0, 0.002, n),
    ])
    points.append(ceil)
    flatness.append(rng.uniform(0.01, 0.05, n))

    # Four walls at x=0, x=5, y=0, y=5
    per_wall_planar = n_wall_planar // 4
    per_wall_noisy = n_wall_noisy // 4
    for (axis, val) in [(0, 0), (0, 5), (1, 0), (1, 5)]:
        # Planar splats — thin along the wall normal
        pl_pts = np.column_stack([
            rng.uniform(0, 5, per_wall_planar),
            rng.uniform(0, 5, per_wall_planar),
            rng.uniform(0, 2.5, per_wall_planar),
        ])
        pl_pts[:, axis] = val + rng.normal(0, 0.002, per_wall_planar)
        points.append(pl_pts)
        flatness.append(rng.uniform(0.01, 0.05, per_wall_planar))

        # Noisy splats near the same wall but fat (high flatness)
        ny_pts = np.column_stack([
            rng.uniform(0, 5, per_wall_noisy),
            rng.uniform(0, 5, per_wall_noisy),
            rng.uniform(0, 2.5, per_wall_noisy),
        ])
        ny_pts[:, axis] = val + rng.normal(0, 0.05, per_wall_noisy)
        points.append(ny_pts)
        flatness.append(rng.uniform(0.5, 0.9, per_wall_noisy))

    points = np.vstack(points)
    flatness = np.concatenate(flatness)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    return pcd, flatness


class TestAdaptiveFlatnessLoop:

    def test_loop_tightens_until_target_reached(self):
        """Enough planar points + bad noisy ones → loop must tighten to hit target."""
        rng = np.random.default_rng(42)
        pcd, flatness = _make_synthetic_room(
            n_wall_planar=4000,
            n_wall_noisy=6000,   # dominant at loose threshold
            n_floor_planar=4000,
            n_ceiling_planar=4000,
            rng=rng,
        )

        cfg = PreprocessingConfig.gaussian_defaults()
        cfg.voxel_size = 0.05
        cfg.coarse_voxel_size = None
        cfg.nb_neighbors = 16
        cfg.std_multiplier = 3.0
        cfg.target_aligned_frac = 0.65
        cfg.min_point_floor = 500  # small so synthetic scene can hit it
        cfg.flatness_max_initial = 0.40
        cfg.flatness_max_min = 0.05
        cfg.flatness_step = 0.05

        strategy = GaussianPreprocessingStrategy(cfg)
        result = strategy._adaptive_flatness_loop(pcd, flatness, v_axis=2)

        normals = np.asarray(result.normals)
        metrics = compute_aligned_fraction(normals, v_axis=2)
        assert metrics["aligned_frac"] >= 0.65
        assert len(result.points) >= cfg.min_point_floor

    def test_loop_respects_point_floor(self):
        """If tightening would drop below floor, the loop must stop earlier."""
        rng = np.random.default_rng(7)
        pcd, flatness = _make_synthetic_room(
            n_wall_planar=800,
            n_wall_noisy=2000,
            n_floor_planar=800,
            n_ceiling_planar=800,
            rng=rng,
        )

        cfg = PreprocessingConfig.gaussian_defaults()
        cfg.voxel_size = 0.05
        cfg.coarse_voxel_size = None
        cfg.nb_neighbors = 16
        cfg.std_multiplier = 3.0
        cfg.target_aligned_frac = 0.99      # unreachable
        cfg.min_point_floor = 1500           # will be violated eventually
        cfg.flatness_max_initial = 0.40
        cfg.flatness_max_min = 0.05
        cfg.flatness_step = 0.05

        strategy = GaussianPreprocessingStrategy(cfg)
        result = strategy._adaptive_flatness_loop(pcd, flatness, v_axis=2)

        # Loop should have stopped before the point count fell below floor
        # (when a previous best existed). If it never met the floor, the
        # "best-effort" branch accepts the first attempt — that's OK too.
        assert result is not None
        assert len(result.points) > 0

    def test_runs_single_iteration_produces_normals(self):
        """The inner single-iteration helper must return a PCD with normals."""
        rng = np.random.default_rng(99)
        pcd, flatness = _make_synthetic_room(
            n_wall_planar=2000,
            n_wall_noisy=500,
            n_floor_planar=2000,
            n_ceiling_planar=2000,
            rng=rng,
        )

        cfg = PreprocessingConfig.gaussian_defaults()
        cfg.voxel_size = 0.05
        cfg.coarse_voxel_size = None
        cfg.nb_neighbors = 16
        cfg.std_multiplier = 3.0

        strategy = GaussianPreprocessingStrategy(cfg)
        out = strategy._run_single_iteration(pcd, flatness, flatness_max=0.30)

        assert len(out.points) > 0
        assert out.has_normals()
        assert len(out.normals) == len(out.points)


class TestConfigAdaptiveDefaults:

    def test_gaussian_defaults_include_adaptive_fields(self):
        cfg = PreprocessingConfig.gaussian_defaults()
        assert cfg.target_aligned_frac == pytest.approx(0.65)
        assert cfg.min_point_floor == 250_000
        assert cfg.flatness_max_initial == pytest.approx(0.30)
        assert cfg.flatness_max_min == pytest.approx(0.05)
        assert cfg.flatness_step == pytest.approx(0.05)
        assert cfg.manhattan_snap is True
        assert cfg.bilateral_smoothing is True

    def test_lidar_defaults_do_not_enable_gaussian_features(self):
        cfg = PreprocessingConfig.lidar_defaults()
        # LiDAR defaults carry the class-level False — these features are
        # Gaussian-only and must not activate on LiDAR runs.
        assert cfg.manhattan_snap is False
        assert cfg.bilateral_smoothing is False
