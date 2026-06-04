"""
Shared fixtures for pipeline tests.

Creates synthetic point clouds so tests don't require real scan data.
"""

import sys
import os
import pytest

# numpy and open3d are only needed by the synthetic-point-cloud fixtures below.
# Import them lazily so tests that don't touch point clouds (e.g. the HTTP
# service contract tests, and CI lanes without the heavy 3D stack) can still be
# collected and run instead of the whole session aborting at import time.
# Fixtures that need the 3D stack skip cleanly via ``_require_o3d()`` — and
# since open3d depends on numpy, a present open3d guarantees a present numpy.
try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the install environment
    np = None

try:
    import open3d as o3d
except ImportError:  # pragma: no cover - depends on the install environment
    o3d = None


def _require_o3d():
    """Skip the calling test if open3d isn't installed in this environment."""
    if o3d is None:
        pytest.skip("open3d not installed in this environment")
    return o3d

# Put only the project root on sys.path and import stage modules as packages
# (e.g. ``from preprocessing.config import ...``), exactly as run_pipeline.py
# does. Do NOT add the individual stage dirs: preprocessing/ and segmentation/
# both contain a ``config.py``, so injecting both lets a bare ``from config
# import ...`` resolve to whichever wins the sys.path race — a collision that
# only surfaces once the whole suite is collected together. Package-qualified
# imports make each module unambiguous.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.fixture
def synthetic_box_pcd():
    """
    A synthetic point cloud shaped like a hollow box room (~1000 points).
    Has floor, ceiling, and 4 walls — useful for testing segmentation logic.
    """
    _require_o3d()
    points = []
    density = 10  # points per meter

    # Floor (z=0 plane)
    for x in np.linspace(0, 3, 3 * density):
        for y in np.linspace(0, 4, 4 * density):
            points.append([x, y, 0.0])

    # Ceiling (z=2.5 plane)
    for x in np.linspace(0, 3, 3 * density):
        for y in np.linspace(0, 4, 4 * density):
            points.append([x, y, 2.5])

    # Wall x=0
    for y in np.linspace(0, 4, 4 * density):
        for z in np.linspace(0, 2.5, 3 * density):
            points.append([0.0, y, z])

    # Wall x=3
    for y in np.linspace(0, 4, 4 * density):
        for z in np.linspace(0, 2.5, 3 * density):
            points.append([3.0, y, z])

    # Wall y=0
    for x in np.linspace(0, 3, 3 * density):
        for z in np.linspace(0, 2.5, 3 * density):
            points.append([x, 0.0, z])

    # Wall y=4
    for x in np.linspace(0, 3, 3 * density):
        for z in np.linspace(0, 2.5, 3 * density):
            points.append([x, 4.0, z])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points))
    return pcd


@pytest.fixture
def synthetic_plane_pcd():
    """A flat point cloud on the XY plane (z=0), 500 points."""
    _require_o3d()
    rng = np.random.default_rng(42)
    n = 500
    points = np.column_stack([
        rng.uniform(0, 5, n),
        rng.uniform(0, 5, n),
        rng.normal(0, 0.001, n),  # tiny z noise
    ])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


@pytest.fixture
def synthetic_cluster_pcd():
    """A small blob of points centered near origin (~100 points)."""
    _require_o3d()
    rng = np.random.default_rng(99)
    points = rng.normal(0, 0.3, (100, 3))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


@pytest.fixture
def synthetic_two_storey_pcd():
    """
    Two hollow box rooms stacked vertically with a 0.3m thick slab between.

    Storey 1: floor z=0, ceiling z=2.5 (6x8m footprint)
    Slab: z=2.5 to z=2.8
    Storey 2: floor z=2.8, ceiling z=5.3

    Footprint (6x8m) > total height (5.3m) so Z is correctly detected
    as vertical axis (smallest range convention).
    """
    _require_o3d()
    points = []
    density = 10  # points per meter

    def add_box(z_floor, z_ceiling, x_range=(0, 6), y_range=(0, 8)):
        # Floor
        for x in np.linspace(x_range[0], x_range[1], int((x_range[1]-x_range[0]) * density)):
            for y in np.linspace(y_range[0], y_range[1], int((y_range[1]-y_range[0]) * density)):
                points.append([x, y, z_floor])
        # Ceiling
        for x in np.linspace(x_range[0], x_range[1], int((x_range[1]-x_range[0]) * density)):
            for y in np.linspace(y_range[0], y_range[1], int((y_range[1]-y_range[0]) * density)):
                points.append([x, y, z_ceiling])
        # Wall x=0
        for y in np.linspace(y_range[0], y_range[1], int((y_range[1]-y_range[0]) * density)):
            for z in np.linspace(z_floor, z_ceiling, int((z_ceiling-z_floor) * density)):
                points.append([x_range[0], y, z])
        # Wall x=max
        for y in np.linspace(y_range[0], y_range[1], int((y_range[1]-y_range[0]) * density)):
            for z in np.linspace(z_floor, z_ceiling, int((z_ceiling-z_floor) * density)):
                points.append([x_range[1], y, z])
        # Wall y=0
        for x in np.linspace(x_range[0], x_range[1], int((x_range[1]-x_range[0]) * density)):
            for z in np.linspace(z_floor, z_ceiling, int((z_ceiling-z_floor) * density)):
                points.append([x, y_range[0], z])
        # Wall y=max
        for x in np.linspace(x_range[0], x_range[1], int((x_range[1]-x_range[0]) * density)):
            for z in np.linspace(z_floor, z_ceiling, int((z_ceiling-z_floor) * density)):
                points.append([x, y_range[1], z])

    # Storey 1
    add_box(0.0, 2.5)
    # Slab between storeys (dense horizontal surface)
    for x in np.linspace(0, 6, 6 * density):
        for y in np.linspace(0, 8, 8 * density):
            for z in np.linspace(2.5, 2.8, 4):  # 4 layers in slab
                points.append([x, y, z])
    # Storey 2
    add_box(2.8, 5.3)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points))
    return pcd


@pytest.fixture
def tmp_ply_file(tmp_path, synthetic_plane_pcd):
    """Write a synthetic point cloud to a temporary .ply file."""
    _require_o3d()
    ply_path = str(tmp_path / "test_cloud.ply")
    o3d.io.write_point_cloud(ply_path, synthetic_plane_pcd)
    return ply_path
