"""
Tests for geometric utility functions used across the pipeline.

These functions (PCA, plane math, grid operations) are pure math with
no file I/O dependencies, so they're tested by importing them directly.

Note: compute_pca_for_cluster lives in pipeline.py which can't be imported
(depends on deleted utils/ modules). The function is re-defined here for
testing. When pipeline.py is refactored, import it directly instead.
"""

import numpy as np
import open3d as o3d
import pytest


# ── Re-defined from pipeline.py (pure function, no dependencies) ──

def compute_pca_for_cluster(cluster_pcd):
    points = np.asarray(cluster_pcd.points)
    if len(points) < 3:
        return None, None
    centroid = np.mean(points, axis=0)
    points_centered = points - centroid
    cov = np.cov(points_centered.T)
    eig_val, eig_vec = np.linalg.eig(cov)
    sorted_indices = np.argsort(eig_val)[::-1]
    eig_val = eig_val[sorted_indices]
    eig_vec = eig_vec[:, sorted_indices]
    return centroid, eig_vec


# ── Re-defined from segmentation/clustering.py ──

def compute_pca_shape(points):
    cov = np.cov(points.T)
    eigenvalues = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    l1, l2, l3 = eigenvalues
    eigenvectors = np.linalg.eigh(cov)[1][:, ::-1]
    return {
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'linearity': (l1 - l2) / l1,
        'planarity': (l2 - l3) / l1,
        'sphericity': l3 / l1,
        'thickness_ratio': np.sqrt(l3) / (np.sqrt(l1) + 1e-10),
    }


def point_to_plane_distance_single(point, plane_eq):
    a, b, c, d = plane_eq
    return abs(a * point[0] + b * point[1] + c * point[2] + d) / np.sqrt(a**2 + b**2 + c**2)


def get_plane_basis(normal):
    normal = normal / np.linalg.norm(normal)
    if abs(normal[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)
    return u, v


# ════════════════════════════════════════════════════════════════
#  TESTS
# ════════════════════════════════════════════════════════════════


class TestComputePcaForCluster:

    def test_returns_centroid_and_eigenvectors(self, synthetic_cluster_pcd):
        centroid, eig_vec = compute_pca_for_cluster(synthetic_cluster_pcd)

        assert centroid is not None
        assert eig_vec is not None
        assert centroid.shape == (3,)
        assert eig_vec.shape == (3, 3)

    def test_centroid_is_mean(self, synthetic_cluster_pcd):
        centroid, _ = compute_pca_for_cluster(synthetic_cluster_pcd)
        expected = np.mean(np.asarray(synthetic_cluster_pcd.points), axis=0)
        np.testing.assert_allclose(centroid, expected)

    def test_eigenvectors_are_orthogonal(self, synthetic_cluster_pcd):
        _, eig_vec = compute_pca_for_cluster(synthetic_cluster_pcd)
        # Columns should be orthogonal
        dot_01 = abs(np.dot(eig_vec[:, 0], eig_vec[:, 1]))
        dot_02 = abs(np.dot(eig_vec[:, 0], eig_vec[:, 2]))
        dot_12 = abs(np.dot(eig_vec[:, 1], eig_vec[:, 2]))
        assert dot_01 < 1e-6
        assert dot_02 < 1e-6
        assert dot_12 < 1e-6

    def test_too_few_points_returns_none(self):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [1, 1, 1]]))
        centroid, eig_vec = compute_pca_for_cluster(pcd)
        assert centroid is None
        assert eig_vec is None

    def test_flat_plane_first_component_in_plane(self):
        """For points on XY plane, largest variance should be in XY, not Z."""
        rng = np.random.default_rng(42)
        points = np.column_stack([
            rng.uniform(0, 10, 200),
            rng.uniform(0, 10, 200),
            np.zeros(200),
        ])
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        centroid, eig_vec = compute_pca_for_cluster(pcd)

        # First eigenvector (largest variance) should have near-zero Z component
        first_pc = eig_vec[:, 0]
        assert abs(first_pc[2]) < 0.1

        # Third eigenvector (smallest variance) should be ~along Z
        third_pc = eig_vec[:, 2]
        assert abs(third_pc[2]) > 0.9


class TestComputePcaShape:

    def test_shape_descriptors_sum(self):
        """Linearity + planarity + sphericity should approximately equal 1."""
        rng = np.random.default_rng(42)
        points = rng.normal(0, 1, (200, 3))
        shape = compute_pca_shape(points)
        total = shape['linearity'] + shape['planarity'] + shape['sphericity']
        np.testing.assert_allclose(total, 1.0, atol=1e-10)

    def test_spherical_cloud_has_high_sphericity(self):
        rng = np.random.default_rng(42)
        points = rng.normal(0, 1, (500, 3))  # isotropic
        shape = compute_pca_shape(points)
        assert shape['sphericity'] > 0.3

    def test_flat_plane_has_high_planarity(self):
        rng = np.random.default_rng(42)
        points = np.column_stack([
            rng.uniform(0, 5, 500),
            rng.uniform(0, 5, 500),
            rng.normal(0, 0.01, 500),  # very thin
        ])
        shape = compute_pca_shape(points)
        assert shape['planarity'] > 0.5
        assert shape['thickness_ratio'] < 0.1

    def test_linear_cloud_has_high_linearity(self):
        rng = np.random.default_rng(42)
        points = np.column_stack([
            rng.uniform(0, 10, 500),
            rng.normal(0, 0.01, 500),
            rng.normal(0, 0.01, 500),
        ])
        shape = compute_pca_shape(points)
        assert shape['linearity'] > 0.5

    def test_eigenvalues_descending(self):
        rng = np.random.default_rng(42)
        points = rng.normal(0, 1, (200, 3))
        shape = compute_pca_shape(points)
        evs = shape['eigenvalues']
        assert evs[0] >= evs[1] >= evs[2]


class TestPointToPlaneDistance:

    def test_point_on_plane_has_zero_distance(self):
        # Plane: z = 0 → equation: 0x + 0y + 1z + 0 = 0
        dist = point_to_plane_distance_single([1, 2, 0], [0, 0, 1, 0])
        assert abs(dist) < 1e-10

    def test_known_distance(self):
        # Point (0,0,5) to plane z=0
        dist = point_to_plane_distance_single([0, 0, 5], [0, 0, 1, 0])
        np.testing.assert_allclose(dist, 5.0)

    def test_arbitrary_plane(self):
        # Plane: x + y + z = 3 → [1, 1, 1, -3]
        # Point (0,0,0): distance = |0+0+0-3| / sqrt(3) = 3/sqrt(3)
        dist = point_to_plane_distance_single([0, 0, 0], [1, 1, 1, -3])
        expected = 3.0 / np.sqrt(3.0)
        np.testing.assert_allclose(dist, expected, atol=1e-10)


class TestGetPlaneBasis:

    def test_basis_vectors_orthogonal_to_normal(self):
        normal = np.array([0, 0, 1.0])
        u, v = get_plane_basis(normal)

        assert abs(np.dot(u, normal)) < 1e-10
        assert abs(np.dot(v, normal)) < 1e-10

    def test_basis_vectors_orthogonal_to_each_other(self):
        normal = np.array([1, 1, 1.0])
        u, v = get_plane_basis(normal)

        assert abs(np.dot(u, v)) < 1e-10

    def test_basis_vectors_are_unit(self):
        normal = np.array([0.5, 0.3, 0.8])
        u, v = get_plane_basis(normal)

        np.testing.assert_allclose(np.linalg.norm(u), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-10)

    def test_works_with_x_aligned_normal(self):
        """Edge case: normal along X triggers the alternate reference vector."""
        normal = np.array([1.0, 0, 0])
        u, v = get_plane_basis(normal)

        assert abs(np.dot(u, normal)) < 1e-10
        assert abs(np.dot(v, normal)) < 1e-10
        assert abs(np.dot(u, v)) < 1e-10
