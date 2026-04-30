"""
Tests for the shared normal helpers in preprocessing/base.py:
    - detect_vertical_axis
    - compute_aligned_fraction
    - bilateral_normal_smoothing
    - manhattan_snap_normals

These helpers are shared between the Gaussian preprocessing adaptive
loop and evaluate.py, so the tests verify the contract both callers
rely on.
"""

import numpy as np
import open3d as o3d
import pytest

from preprocessing.base import (
    detect_vertical_axis,
    compute_aligned_fraction,
    bilateral_normal_smoothing,
    manhattan_snap_normals,
    VERTICAL_THRESHOLD,
    HORIZONTAL_THRESHOLD,
)


class TestDetectVerticalAxis:

    def test_z_is_vertical_when_height_is_smallest(self):
        # Footprint 10x8, height 3 → Z is the smallest range
        pts = np.array([
            [0, 0, 0], [10, 0, 0], [10, 8, 0], [0, 8, 0],
            [0, 0, 3], [10, 0, 3], [10, 8, 3], [0, 8, 3],
        ])
        assert detect_vertical_axis(pts) == 2

    def test_y_is_vertical_when_second_axis_is_smallest(self):
        pts = np.array([
            [0, 0, 0], [10, 0, 0], [10, 0, 8], [0, 0, 8],
            [0, 3, 0], [10, 3, 0], [10, 3, 8], [0, 3, 8],
        ])
        assert detect_vertical_axis(pts) == 1


class TestComputeAlignedFraction:

    def test_all_vertical_normals_count_as_horizontal(self):
        # Normals straight up on Z → |n·v| = 1 → horizontal class
        normals = np.tile([0, 0, 1.0], (100, 1))
        result = compute_aligned_fraction(normals, v_axis=2)
        assert result["aligned_frac"] == pytest.approx(1.0)
        assert result["n_horizontal"] == 100
        assert result["n_vertical"] == 0

    def test_all_wall_normals_count_as_vertical(self):
        # Normals on the X direction → |n·v_z| = 0 → vertical/wall class
        normals = np.tile([1.0, 0, 0], (100, 1))
        result = compute_aligned_fraction(normals, v_axis=2)
        assert result["aligned_frac"] == pytest.approx(1.0)
        assert result["n_vertical"] == 100
        assert result["n_horizontal"] == 0

    def test_45_degree_normals_are_mixed(self):
        # |n·v_z| = 1/√2 ≈ 0.707 — in the "bathtub" between 0.15 and 0.85
        normals = np.tile([1/np.sqrt(2), 0, 1/np.sqrt(2)], (100, 1))
        result = compute_aligned_fraction(normals, v_axis=2)
        assert result["aligned_frac"] == pytest.approx(0.0)

    def test_empty_input(self):
        normals = np.zeros((0, 3))
        result = compute_aligned_fraction(normals, v_axis=2)
        assert result["aligned_frac"] == 0.0
        assert result["n_total"] == 0


class TestBilateralNormalSmoothing:

    def _make_pcd(self, points, normals):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.normals = o3d.utility.Vector3dVector(normals)
        return pcd

    def test_consensus_pulls_noisy_normals_into_line(self):
        # Build a dense planar patch where 95% of normals point up, 5% tilted.
        # Smoothing should pull the tilted ones back toward up.
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, 1, (400, 3))
        pts[:, 2] = 0.0  # flat patch on XY plane

        up = np.tile([0.0, 0.0, 1.0], (400, 1))
        # Tilt 20 random points by ~30° toward +X
        bad_idx = rng.choice(400, size=20, replace=False)
        tilt = np.array([0.5, 0.0, np.sqrt(1 - 0.25)])
        up[bad_idx] = tilt

        pcd = self._make_pcd(pts, up)
        before = compute_aligned_fraction(np.asarray(pcd.normals), v_axis=2)["aligned_frac"]

        pcd = bilateral_normal_smoothing(
            pcd, radius=0.25, iterations=3, angle_deg=20.0, max_nn=30,
        )

        after = compute_aligned_fraction(np.asarray(pcd.normals), v_axis=2)["aligned_frac"]
        assert after >= before
        # With 95% agreement neighbors, the 5% outliers should be pulled back
        # far enough that aligned_frac climbs substantially.
        assert after > 0.95

    def test_unit_length_preserved(self):
        rng = np.random.default_rng(1)
        pts = rng.uniform(0, 1, (200, 3))
        normals = rng.normal(size=(200, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)

        pcd = self._make_pcd(pts, normals)
        pcd = bilateral_normal_smoothing(
            pcd, radius=0.3, iterations=1, angle_deg=30.0, max_nn=20,
        )

        out = np.asarray(pcd.normals)
        lens = np.linalg.norm(out, axis=1)
        assert np.allclose(lens, 1.0, atol=1e-6)


class TestManhattanSnapNormals:

    def _make_pcd(self, normals):
        pts = np.zeros((len(normals), 3))
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(normals))
        return pcd

    def test_normals_within_tolerance_snap_to_pure_axis(self):
        # A normal tilted 5° from +Z should snap to pure +Z with tol=12°
        theta = np.deg2rad(5.0)
        tilted = np.array([[np.sin(theta), 0.0, np.cos(theta)]])
        pcd = self._make_pcd(tilted)
        pcd = manhattan_snap_normals(pcd, v_axis=2, tolerance_deg=12.0)

        snapped = np.asarray(pcd.normals)[0]
        np.testing.assert_allclose(snapped, [0, 0, 1.0], atol=1e-6)

    def test_normals_outside_tolerance_untouched(self):
        # A normal tilted 30° from +Z should NOT snap (tol=12°)
        theta = np.deg2rad(30.0)
        tilted = np.array([[np.sin(theta), 0.0, np.cos(theta)]])
        pcd = self._make_pcd(tilted)
        pcd = manhattan_snap_normals(pcd, v_axis=2, tolerance_deg=12.0)

        out = np.asarray(pcd.normals)[0]
        np.testing.assert_allclose(out, tilted[0], atol=1e-6)

    def test_horizontal_projection_zeros_vertical_component(self):
        # A wall-ish normal tilted 5° off horizontal should collapse onto XY.
        theta = np.deg2rad(5.0)
        wall = np.array([[np.cos(theta), 0.0, np.sin(theta)]])
        pcd = self._make_pcd(wall)
        pcd = manhattan_snap_normals(pcd, v_axis=2, tolerance_deg=12.0)

        snapped = np.asarray(pcd.normals)[0]
        assert abs(snapped[2]) < 1e-6
        np.testing.assert_allclose(np.linalg.norm(snapped), 1.0, atol=1e-6)

    def test_sign_preserved_on_vertical_snap(self):
        # Downward-pointing normal should snap to -Z, not +Z
        theta = np.deg2rad(5.0)
        tilted_down = np.array([[np.sin(theta), 0.0, -np.cos(theta)]])
        pcd = self._make_pcd(tilted_down)
        pcd = manhattan_snap_normals(pcd, v_axis=2, tolerance_deg=12.0)

        snapped = np.asarray(pcd.normals)[0]
        np.testing.assert_allclose(snapped, [0, 0, -1.0], atol=1e-6)
