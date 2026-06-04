"""
Tests for segmentation/storey_separation.py — 3D voxel-based storey separation.
"""

import numpy as np
import open3d as o3d
import pytest

from segmentation.storey_separation import (
    voxelize_point_cloud,
    extract_empty_space_components,
    group_components_into_storeys,
    assign_points_to_storeys,
    detect_storeys_voxel,
    build_storeys_from_hard_splits,
    detect_axes,
)


class TestSingleStorey:
    """Single-storey point cloud should return exactly 1 storey."""

    def test_single_storey_returns_one(self, synthetic_box_pcd):
        storeys = detect_storeys_voxel(synthetic_box_pcd)
        assert len(storeys) == 1
        assert storeys[0]['storey_index'] == 1


class TestTwoStorey:
    """Two-storey point cloud with a thick slab between storeys."""

    def test_two_storey_separation(self, synthetic_two_storey_pcd):
        storeys = detect_storeys_voxel(synthetic_two_storey_pcd)
        assert len(storeys) == 2
        # Both storeys should have substantial points
        for s in storeys:
            assert len(s['pcd'].points) > 100

    def test_hard_boundaries_no_overlap(self, synthetic_two_storey_pcd):
        storeys = detect_storeys_voxel(synthetic_two_storey_pcd)
        if len(storeys) >= 2:
            for i in range(len(storeys) - 1):
                assert storeys[i]['height_max'] <= storeys[i + 1]['height_min'], \
                    f"Storey {i+1} max ({storeys[i]['height_max']:.3f}) > " \
                    f"storey {i+2} min ({storeys[i+1]['height_min']:.3f})"

    def test_no_point_duplication(self, synthetic_two_storey_pcd):
        storeys = detect_storeys_voxel(synthetic_two_storey_pcd)
        total_assigned = sum(len(s['pcd'].points) for s in storeys)
        total_input = len(synthetic_two_storey_pcd.points)
        assert total_assigned == total_input, \
            f"Point count mismatch: {total_assigned} assigned vs {total_input} input"


class TestVoxelization:
    """Test the voxelize_point_cloud function."""

    def test_voxelize_round_trip(self, synthetic_box_pcd):
        points = np.asarray(synthetic_box_pcd.points)
        occupied, origin, shape = voxelize_point_cloud(points, 0.1)

        # All points should map to valid voxel indices
        indices = np.floor((points - origin) / 0.1).astype(int)
        for dim in range(3):
            assert np.all(indices[:, dim] >= 0)
            assert np.all(indices[:, dim] < shape[dim])

        # Grid should have some occupied voxels
        assert np.sum(occupied) > 0


class TestEmptySpaceComponents:
    """Test empty space extraction from voxel grids."""

    def test_two_boxes_two_components(self, synthetic_two_storey_pcd):
        points = np.asarray(synthetic_two_storey_pcd.points)
        occupied, origin, shape = voxelize_point_cloud(points, 0.05)

        voxel_volume = 0.05 ** 3
        min_voxels = max(1, int(1.0 / voxel_volume))  # 1 m³ min

        labeled, n_comp = extract_empty_space_components(
            occupied, min_voxels, slab_dilation_voxels=1)

        # Should find at least 2 large empty-space components
        # (the interior of each storey)
        assert n_comp >= 2, f"Expected >=2 components, got {n_comp}"


class TestFurnitureDoesNotSplit:
    """Adding furniture blobs inside a single storey should not create extra storeys."""

    def test_furniture_does_not_split_storey(self, synthetic_box_pcd):
        points = np.asarray(synthetic_box_pcd.points).copy()

        # Add random furniture blobs inside the box (z=0.3 to z=2.2)
        rng = np.random.default_rng(42)
        for _ in range(5):
            cx, cy, cz = rng.uniform(0.5, 2.5), rng.uniform(0.5, 3.5), rng.uniform(0.5, 2.0)
            blob = rng.normal([cx, cy, cz], 0.15, (50, 3))
            points = np.vstack([points, blob])

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        storeys = detect_storeys_voxel(pcd)
        assert len(storeys) == 1


class TestForceSplitHeights:
    """Test build_storeys_from_hard_splits with manual split heights."""

    def test_force_split_heights(self, synthetic_two_storey_pcd):
        storeys = build_storeys_from_hard_splits(
            synthetic_two_storey_pcd, [2.65])  # midpoint of slab

        assert len(storeys) == 2

        # Hard boundaries — no overlap
        assert storeys[0]['height_max'] <= storeys[1]['height_min']

        # No point duplication
        total = sum(len(s['pcd'].points) for s in storeys)
        assert total == len(synthetic_two_storey_pcd.points)

        # Both storeys have points
        for s in storeys:
            assert len(s['pcd'].points) > 0
