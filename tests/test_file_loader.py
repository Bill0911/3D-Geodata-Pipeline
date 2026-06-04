"""
Tests for utils/file_loader.py — the unified point cloud loader.

Tests format dispatch, .ply loading, error handling, and format registry.
LAS/LCC loading is tested structurally (not with real files) since those
formats require specific binary data.
"""

import os
import numpy as np
import open3d as o3d
import pytest

from preprocessing.file_loader import (
    load_point_cloud,
    load_ply,
    _FORMAT_LOADERS,
)


class TestFormatRegistry:
    """Test that the format dispatch table is correctly configured."""

    def test_supported_formats(self):
        assert ".ply" in _FORMAT_LOADERS
        assert ".las" in _FORMAT_LOADERS
        assert ".laz" in _FORMAT_LOADERS
        assert ".lcc" in _FORMAT_LOADERS

    def test_las_and_laz_share_loader(self):
        assert _FORMAT_LOADERS[".las"] is _FORMAT_LOADERS[".laz"]


class TestLoadPly:
    """Test .ply loading with synthetic files."""

    def test_load_ply_returns_point_cloud(self, tmp_ply_file):
        pcd = load_ply(tmp_ply_file)
        assert isinstance(pcd, o3d.geometry.PointCloud)
        assert len(pcd.points) == 500

    def test_load_ply_preserves_coordinates(self, tmp_path, synthetic_plane_pcd):
        ply_path = str(tmp_path / "coords_test.ply")
        o3d.io.write_point_cloud(ply_path, synthetic_plane_pcd)

        loaded = load_ply(ply_path)
        original_pts = np.asarray(synthetic_plane_pcd.points)
        loaded_pts = np.asarray(loaded.points)

        np.testing.assert_allclose(loaded_pts, original_pts, atol=1e-6)

    def test_load_ply_with_colors(self, tmp_path):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64))
        pcd.colors = o3d.utility.Vector3dVector(np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64))

        ply_path = str(tmp_path / "colored.ply")
        o3d.io.write_point_cloud(ply_path, pcd)

        loaded = load_ply(ply_path)
        assert len(loaded.colors) == 2

    def test_load_ply_empty_file_raises(self, tmp_path):
        pcd = o3d.geometry.PointCloud()
        ply_path = str(tmp_path / "empty.ply")
        o3d.io.write_point_cloud(ply_path, pcd)

        with pytest.raises(ValueError, match="empty or unreadable"):
            load_ply(ply_path)


class TestLoadPointCloud:
    """Test the unified load_point_cloud dispatcher."""

    def test_dispatches_to_ply(self, tmp_ply_file):
        pcd = load_point_cloud(tmp_ply_file)
        assert isinstance(pcd, o3d.geometry.PointCloud)
        assert len(pcd.points) == 500

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            load_point_cloud("/nonexistent/path/cloud.ply")

    def test_unsupported_format_raises(self, tmp_path):
        bad_file = tmp_path / "cloud.xyz"
        bad_file.write_text("fake data")

        with pytest.raises(ValueError, match="Unsupported"):
            load_point_cloud(str(bad_file))

    def test_lod_param_ignored_for_ply(self, tmp_ply_file):
        pcd = load_point_cloud(tmp_ply_file, lod=0)
        assert len(pcd.points) == 500
