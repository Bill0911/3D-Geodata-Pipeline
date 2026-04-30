"""
Tests for region growing wall-line barriers (Approach A) and
watershed room splitting (Approach B).

Uses synthetic data — no real scan files needed.
"""

import sys
import os
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEGMENTATION_DIR = os.path.join(PROJECT_ROOT, "segmentation")
# Insert segmentation LAST so it wins over preprocessing for 'config'
sys.path.insert(0, os.path.join(PROJECT_ROOT, "preprocessing"))
sys.path.insert(0, SEGMENTATION_DIR)

from region_growing import (
    _fit_2d_line_segments,
    _draw_line_segments_on_grid,
    _detect_and_close_wall_gaps,
    _load_wall_segments,
    _split_rooms_watershed,
    _UnionFind,
    points_to_grid,
)
from config import SegmentationConfig
from scipy import ndimage


# ──────────────────────────────────────────────────────────────────────
#  Approach A — Wall-Line Barriers
# ──────────────────────────────────────────────────────────────────────

class TestFit2dLineSegments:
    """Tests for _fit_2d_line_segments."""

    def test_straight_line(self):
        """Points along a single straight line produce one segment."""
        rng = np.random.default_rng(42)
        n = 200
        t = np.linspace(0, 5, n)
        # Line along y = 2x + 1, with small noise
        pts = np.column_stack([t, 2 * t + 1]) + rng.normal(0, 0.005, (n, 2))

        segs = _fit_2d_line_segments(pts, residual_threshold=0.03,
                                     min_points=20, min_length_m=0.3)
        assert len(segs) >= 1
        # First segment should cover most of the line length (~5m long)
        (x1, y1), (x2, y2) = segs[0]
        seg_len = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        assert seg_len > 4.0, f"Expected segment > 4m, got {seg_len:.2f}m"

    def test_l_shaped_wall(self):
        """Points forming an L-shape produce two segments."""
        rng = np.random.default_rng(7)
        n = 150
        # Horizontal arm: y=0, x from 0 to 3
        t1 = np.linspace(0, 3, n)
        arm1 = np.column_stack([t1, np.zeros(n)]) + rng.normal(0, 0.005, (n, 2))
        # Vertical arm: x=3, y from 0 to 3
        t2 = np.linspace(0, 3, n)
        arm2 = np.column_stack([3 * np.ones(n), t2]) + rng.normal(0, 0.005, (n, 2))

        pts = np.vstack([arm1, arm2])
        segs = _fit_2d_line_segments(pts, residual_threshold=0.03,
                                     min_points=20, min_length_m=0.3)
        assert len(segs) >= 2, f"Expected >= 2 segments for L, got {len(segs)}"

    def test_vertical_line(self):
        """Vertical line (x=constant) is handled correctly (rho-theta)."""
        rng = np.random.default_rng(99)
        n = 100
        pts = np.column_stack([
            np.full(n, 2.0) + rng.normal(0, 0.005, n),
            np.linspace(0, 4, n),
        ])
        segs = _fit_2d_line_segments(pts, residual_threshold=0.03,
                                     min_points=20, min_length_m=0.3)
        assert len(segs) >= 1
        (x1, y1), (x2, y2) = segs[0]
        # Both endpoints should be near x=2
        assert abs(x1 - 2.0) < 0.1
        assert abs(x2 - 2.0) < 0.1

    def test_too_few_points_returns_empty(self):
        """Fewer than min_points returns no segments."""
        pts = np.array([[0, 0], [1, 1], [2, 2]], dtype=float)
        segs = _fit_2d_line_segments(pts, residual_threshold=0.03,
                                     min_points=20, min_length_m=0.3)
        assert segs == []


class TestDrawLineOnGrid:
    """Tests for _draw_line_segments_on_grid."""

    def test_horizontal_line(self):
        """Horizontal segment is drawn as 1-cell-wide connected line."""
        origin = np.array([0.0, 0.0])
        grid_res = 0.1
        rows, cols = 20, 50
        segments = [((0.5, 1.0), (4.0, 1.0))]

        barrier = _draw_line_segments_on_grid(segments, origin, grid_res,
                                              rows, cols)
        assert barrier.any(), "Barrier should have cells set"
        # Should be on a single row
        row_idx = int(round(1.0 / grid_res))
        assert np.sum(barrier[row_idx, :]) > 0

    def test_diagonal_line_connected(self):
        """Diagonal line cells should be 8-connected."""
        origin = np.array([0.0, 0.0])
        grid_res = 0.1
        rows, cols = 50, 50
        segments = [((0.0, 0.0), (4.0, 4.0))]

        barrier = _draw_line_segments_on_grid(segments, origin, grid_res,
                                              rows, cols)
        # Bresenham guarantees connectivity
        labeled, n = ndimage.label(barrier, ndimage.generate_binary_structure(2, 2))
        assert n == 1, f"Expected 1 connected component, got {n}"


class TestDetectAndCloseWallGaps:
    """Tests for _detect_and_close_wall_gaps."""

    def test_small_gap_closed(self):
        """Gap < close_max_m is returned as a closing segment."""
        config = SegmentationConfig()
        config.wall_gap_close_max_m = 0.5
        # Two co-linear segments with 0.3m gap
        segments = [
            ((0.0, 0.0), (2.0, 0.0)),
            ((2.3, 0.0), (4.0, 0.0)),
        ]
        closing, doorways = _detect_and_close_wall_gaps(segments, config)
        assert len(closing) == 1, "Should close the 0.3m gap"
        assert len(doorways) == 0

    def test_doorway_gap_identified(self):
        """Gap in doorway range is identified as doorway."""
        config = SegmentationConfig()
        config.wall_gap_close_max_m = 0.5
        config.wall_gap_doorway_min_m = 0.5
        config.wall_gap_doorway_max_m = 1.2
        # Two co-linear segments with 0.8m gap (doorway)
        segments = [
            ((0.0, 0.0), (2.0, 0.0)),
            ((2.8, 0.0), (5.0, 0.0)),
        ]
        closing, doorways = _detect_and_close_wall_gaps(segments, config)
        assert len(closing) == 0
        assert len(doorways) == 1, "Should identify the 0.8m gap as doorway"

    def test_wide_opening_ignored(self):
        """Gap > doorway_max is left alone (no closing, no doorway)."""
        config = SegmentationConfig()
        config.wall_gap_doorway_max_m = 1.2
        segments = [
            ((0.0, 0.0), (2.0, 0.0)),
            ((4.0, 0.0), (6.0, 0.0)),
        ]
        closing, doorways = _detect_and_close_wall_gaps(segments, config)
        assert len(closing) == 0
        assert len(doorways) == 0

    def test_non_colinear_ignored(self):
        """Perpendicular segments are not paired."""
        config = SegmentationConfig()
        segments = [
            ((0.0, 0.0), (3.0, 0.0)),  # horizontal
            ((0.0, 0.0), (0.0, 3.0)),  # vertical
        ]
        closing, doorways = _detect_and_close_wall_gaps(segments, config)
        assert len(closing) == 0
        assert len(doorways) == 0


class TestLoadWallSegments:
    """Tests for _load_wall_segments (re-clustering fallback)."""

    def test_reassignment_two_planes(self):
        """Points from two known planes are correctly re-clustered."""
        config = SegmentationConfig()
        rng = np.random.default_rng(42)

        # Plane 1: x = 0  → equation [1, 0, 0, 0]
        n1 = 50
        pts1 = np.column_stack([
            rng.normal(0, 0.01, n1),
            rng.uniform(0, 3, n1),
            rng.uniform(0, 2.5, n1),
        ])
        # Plane 2: x = 5  → equation [1, 0, 0, -5]
        n2 = 60
        pts2 = np.column_stack([
            rng.normal(5, 0.01, n2),
            rng.uniform(0, 3, n2),
            rng.uniform(0, 2.5, n2),
        ])

        wall_points = np.vstack([pts1, pts2])
        plane_data = {
            'wall_planes': [
                ([1.0, 0.0, 0.0, 0.0], n1),
                ([1.0, 0.0, 0.0, -5.0], n2),
            ],
            'threshold': 0.05,
        }

        # No file on disk → falls back to re-clustering
        segments = _load_wall_segments(
            "/nonexistent", "test", wall_points, plane_data, config
        )
        assert len(segments) == 2
        # Each segment should have approximately the right number of points
        counts = sorted([len(s['points']) for s in segments])
        assert counts[0] >= 40  # n1=50 with some noise tolerance
        assert counts[1] >= 50  # n2=60


# ──────────────────────────────────────────────────────────────────────
#  Approach B — Watershed Room Splitting
# ──────────────────────────────────────────────────────────────────────

class TestUnionFind:
    """Tests for the _UnionFind helper."""

    def test_basic_union(self):
        uf = _UnionFind(5)
        uf.union(1, 2)
        assert uf.find(1) == uf.find(2)
        assert uf.find(1) != uf.find(3)

    def test_transitive_union(self):
        uf = _UnionFind(5)
        uf.union(1, 2)
        uf.union(2, 3)
        assert uf.find(1) == uf.find(3)


class TestWatershedSplitting:
    """Tests for _split_rooms_watershed."""

    def _make_two_room_grid(self, passage_width_cells=2):
        """Create a binary grid with two rooms connected by a narrow passage.

        Room A (left): 30×30 cells
        Passage: passage_width_cells wide, 5 cells long
        Room B (right): 30×30 cells
        """
        rows, cols = 40, 75
        grid = np.zeros((rows, cols), dtype=bool)

        # Room A: rows 5:35, cols 5:35
        grid[5:35, 5:35] = True
        # Room B: rows 5:35, cols 40:70
        grid[5:35, 40:70] = True
        # Passage: centered vertically, connecting the two rooms
        mid = 20
        half = passage_width_cells // 2
        grid[mid - half:mid + half, 35:40] = True

        return grid, rows, cols

    def test_two_rooms_split(self):
        """Two rooms connected by a narrow passage are split."""
        grid, rows, cols = self._make_two_room_grid(passage_width_cells=2)

        config = SegmentationConfig()
        config.watershed_saddle_max_m = 0.6
        config.watershed_saddle_ratio = 0.35
        config.watershed_min_marker_dist_m = 0.8
        config.watershed_min_room_area_m2 = 0.5

        grid_res = 0.05  # 5cm → passage = 10cm wide
        grid_info = {
            'origin': np.array([0.0, 0.0]),
            'rows': rows, 'cols': cols,
        }

        wall_barrier = ~grid & np.ones_like(grid, dtype=bool)
        # Minimal surrounding barrier
        wall_barrier[:, :] = False
        combined_barrier = wall_barrier.copy()

        room_labels = np.zeros((rows, cols), dtype=np.int32)
        room_labels[grid] = 1

        labels, n, barrier, comb = _split_rooms_watershed(
            room_labels, 1, grid, combined_barrier,
            wall_barrier, grid_res, grid_info, config
        )
        assert n >= 2, f"Expected >= 2 rooms, got {n}"

    def test_l_shaped_no_split(self):
        """An L-shaped room (no constriction) should NOT be split."""
        rows, cols = 60, 60
        grid = np.zeros((rows, cols), dtype=bool)

        # Vertical arm: rows 5:55, cols 5:25
        grid[5:55, 5:25] = True
        # Horizontal arm: rows 5:25, cols 5:55
        grid[5:25, 5:55] = True

        config = SegmentationConfig()
        config.watershed_saddle_max_m = 0.6
        config.watershed_saddle_ratio = 0.35
        config.watershed_min_marker_dist_m = 0.8
        config.watershed_min_room_area_m2 = 0.5

        grid_res = 0.05
        grid_info = {
            'origin': np.array([0.0, 0.0]),
            'rows': rows, 'cols': cols,
        }

        wall_barrier = np.zeros((rows, cols), dtype=bool)
        combined_barrier = wall_barrier.copy()
        room_labels = np.zeros((rows, cols), dtype=np.int32)
        room_labels[grid] = 1

        labels, n, barrier, comb = _split_rooms_watershed(
            room_labels, 1, grid, combined_barrier,
            wall_barrier, grid_res, grid_info, config
        )
        # L-shape should stay as 1 room (saddle filter merges)
        assert n == 1, f"Expected 1 room for L-shape, got {n}"

    def test_single_room_no_split(self):
        """A single rectangular room should not be split."""
        rows, cols = 40, 40
        grid = np.zeros((rows, cols), dtype=bool)
        grid[5:35, 5:35] = True

        config = SegmentationConfig()
        grid_res = 0.05
        grid_info = {
            'origin': np.array([0.0, 0.0]),
            'rows': rows, 'cols': cols,
        }

        wall_barrier = np.zeros((rows, cols), dtype=bool)
        combined_barrier = wall_barrier.copy()
        room_labels = np.zeros((rows, cols), dtype=np.int32)
        room_labels[grid] = 1

        labels, n, barrier, comb = _split_rooms_watershed(
            room_labels, 1, grid, combined_barrier,
            wall_barrier, grid_res, grid_info, config
        )
        assert n == 1, f"Expected 1 room for single rect, got {n}"
