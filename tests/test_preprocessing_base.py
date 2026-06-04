"""
Tests for preprocessing/base.py — shared PreprocessingStrategy methods.

Uses a concrete test subclass to access the shared protected methods
(_center_cloud, _statistical_outlier_removal, _estimate_normals, etc.).
"""

import numpy as np
import open3d as o3d
import pytest

from preprocessing.base import PreprocessingStrategy
from preprocessing.config import PreprocessingConfig


class ConcreteStrategy(PreprocessingStrategy):
    """Minimal concrete subclass for testing shared methods."""

    def preprocess(self, file_path: str) -> str:
        return file_path


class TestCenterCloud:

    def test_center_moves_centroid_to_origin(self, synthetic_box_pcd):
        strategy = ConcreteStrategy()
        centered = strategy._center_cloud(synthetic_box_pcd)

        center = np.asarray(centered.get_center())
        np.testing.assert_allclose(center, [0, 0, 0], atol=1e-6)

    def test_center_preserves_point_count(self, synthetic_box_pcd):
        n_before = len(synthetic_box_pcd.points)
        strategy = ConcreteStrategy()
        centered = strategy._center_cloud(synthetic_box_pcd)

        assert len(centered.points) == n_before

    def test_center_preserves_shape(self, synthetic_box_pcd):
        pts_before = np.asarray(synthetic_box_pcd.points)
        extent_before = pts_before.max(axis=0) - pts_before.min(axis=0)

        strategy = ConcreteStrategy()
        centered = strategy._center_cloud(synthetic_box_pcd)

        pts_after = np.asarray(centered.points)
        extent_after = pts_after.max(axis=0) - pts_after.min(axis=0)

        np.testing.assert_allclose(extent_after, extent_before, atol=1e-6)


class TestStatisticalOutlierRemoval:

    def test_removes_outliers(self):
        rng = np.random.default_rng(42)

        # Dense cluster + a few far outliers
        cluster = rng.normal(0, 0.1, (200, 3))
        outliers = np.array([[10, 10, 10], [-10, -10, -10], [5, 5, 5]])
        points = np.vstack([cluster, outliers])

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        config = PreprocessingConfig(nb_neighbors=16, std_multiplier=2.0)
        strategy = ConcreteStrategy(config)
        filtered = strategy._statistical_outlier_removal(pcd)

        assert len(filtered.points) < len(pcd.points)
        # Outliers should be gone — all remaining points near origin
        remaining = np.asarray(filtered.points)
        assert np.all(np.abs(remaining) < 2.0)

    def test_clean_cloud_unchanged(self):
        rng = np.random.default_rng(42)
        points = rng.normal(0, 0.1, (200, 3))

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        config = PreprocessingConfig(nb_neighbors=16, std_multiplier=5.0)
        strategy = ConcreteStrategy(config)
        filtered = strategy._statistical_outlier_removal(pcd)

        # With a generous std_ratio, a clean cluster should lose very few points
        assert len(filtered.points) >= 190


class TestEstimateNormals:

    def test_normals_estimated(self, synthetic_plane_pcd):
        config = PreprocessingConfig(voxel_size=0.5, normal_radius_multiplier=4, normal_max_nn=16)
        strategy = ConcreteStrategy(config)
        result = strategy._estimate_normals(synthetic_plane_pcd)

        assert len(result.normals) == len(result.points)

    def test_plane_normals_aligned_with_z(self, synthetic_plane_pcd):
        """Points on XY plane should have normals pointing ~along Z."""
        config = PreprocessingConfig(voxel_size=0.5, normal_radius_multiplier=4, normal_max_nn=16)
        strategy = ConcreteStrategy(config)
        result = strategy._estimate_normals(synthetic_plane_pcd)

        normals = np.asarray(result.normals)
        z_component = np.abs(normals[:, 2])

        # Most normals should be nearly vertical for a flat XY plane
        assert np.median(z_component) > 0.9
