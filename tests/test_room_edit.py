"""Unit tests for the headless room-edit library (`segmentation/room_edit.py`).

Focus areas:
  * Area parity with Potree's ``Measure.getArea()`` shoelace formula, so the
    number we persist equals what the viewer shows live after an edit.
  * Each vertex edit op recomputes area/centroid correctly.
  * merge / split / validation (shapely-backed) behave on simple cases.
  * recompute_totals rolls per-room areas up to storey + document totals.
"""
import copy
import math

import pytest

from segmentation import room_edit as re


def potree_get_area(ring):
    """Reference reimplementation of Potree's Measure.getArea()
    (src/utils/Measure.js) used as the ground truth for parity tests."""
    area = 0.0
    j = len(ring) - 1
    for i in range(len(ring)):
        p1, p2 = ring[i], ring[j]
        area += (p2[0] + p1[0]) * (p1[1] - p2[1])
        j = i
    return abs(area / 2.0)


# --------------------------------------------------------------------------- #
# Area parity                                                                 #
# --------------------------------------------------------------------------- #
def test_unit_square_area():
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert re.polygon_area(sq) == pytest.approx(1.0)


def test_area_orientation_independent():
    cw = [[0, 0], [0, 1], [1, 1], [1, 0]]
    ccw = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert re.polygon_area(cw) == pytest.approx(re.polygon_area(ccw))


def test_degenerate_ring_zero_area():
    assert re.polygon_area([[0, 0], [1, 1]]) == 0.0
    assert re.polygon_area([]) == 0.0


def test_area_matches_potree_formula_random():
    import random
    rng = random.Random(1234)
    for _ in range(200):
        n = rng.randint(3, 12)
        # Convex polygon from sorted angles guarantees a simple ring.
        cx, cy = rng.uniform(-5, 5), rng.uniform(-5, 5)
        angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
        ring = [[cx + math.cos(a) * rng.uniform(0.5, 4),
                 cy + math.sin(a) * rng.uniform(0.5, 4)] for a in angles]
        assert re.polygon_area(ring) == pytest.approx(potree_get_area(ring))


def test_area_matches_potree_on_real_room():
    # Room 1 from storage/18 app_unfiltered_cut_rooms.json (19 vertices).
    ring = [
        [1.282, -4.291], [2.129, -7.247], [2.404, -7.66], [2.849, -7.673],
        [6.661, -6.293], [7.461, -6.209], [7.491, -5.805], [7.442, -5.819],
        [7.22, -5.011], [7.088, -4.946], [7.154, -4.814], [7.023, -4.748],
        [7.088, -4.683], [6.957, -4.551], [6.957, -4.42], [7.056, -4.321],
        [7.121, -4.387], [7.6, -4.332], [7.741, -2.439],
    ]
    assert re.polygon_area(ring) == pytest.approx(potree_get_area(ring))
    assert re.polygon_area(ring) == pytest.approx(20.0, abs=2.0)


# --------------------------------------------------------------------------- #
# Centroid                                                                    #
# --------------------------------------------------------------------------- #
def test_centroid_unit_square():
    sq = [[0, 0], [2, 0], [2, 2], [0, 2]]
    assert re.ring_centroid(sq) == pytest.approx([1.0, 1.0])


def test_centroid_offset_triangle():
    tri = [[0, 0], [3, 0], [0, 3]]
    assert re.ring_centroid(tri) == pytest.approx([1.0, 1.0])


# --------------------------------------------------------------------------- #
# Vertex edits                                                                #
# --------------------------------------------------------------------------- #
def _square_room():
    return {
        "room_id": 1, "area_m2": 1.0, "centroid": [0.5, 0.5],
        "floor_z": -0.8, "boundary_2d": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "holes_2d": [],
    }


def test_move_vertex_expands_area():
    room = _square_room()
    re.move_vertex(room, 2, 2.0, 2.0)   # push corner outward
    assert room["area_m2"] > 1.0
    assert room["boundary_2d"][2] == [2.0, 2.0]


def test_insert_vertex_on_edge_keeps_area():
    room = _square_room()
    # Insert a collinear midpoint on the bottom edge -> area unchanged.
    re.insert_vertex(room, 1, 0.5, 0.0)
    assert room["area_m2"] == pytest.approx(1.0)
    assert len(room["boundary_2d"]) == 5


def test_delete_vertex_recomputes():
    room = _square_room()
    re.insert_vertex(room, 1, 0.5, 0.0)
    re.delete_vertex(room, 1)
    assert room["area_m2"] == pytest.approx(1.0)
    assert len(room["boundary_2d"]) == 4


def test_delete_vertex_floor_guard():
    room = _square_room()
    re.delete_vertex(room, 0)  # 4 -> 3 ok
    with pytest.raises(ValueError):
        re.delete_vertex(room, 0)  # 3 -> 2 refused


def test_move_vertex_out_of_range():
    with pytest.raises(IndexError):
        re.move_vertex(_square_room(), 99, 0, 0)


# --------------------------------------------------------------------------- #
# Validation / merge / split (shapely)                                        #
# --------------------------------------------------------------------------- #
def test_is_simple():
    assert re.is_simple([[0, 0], [1, 0], [1, 1], [0, 1]]) is True
    bowtie = [[0, 0], [1, 1], [1, 0], [0, 1]]
    assert re.is_simple(bowtie) is False


def test_validate_room_flags_selfintersection():
    room = {"boundary_2d": [[0, 0], [1, 1], [1, 0], [0, 1]], "holes_2d": []}
    assert re.validate_room(room)  # non-empty -> problems found


def test_merge_two_adjacent_squares():
    a = {"room_id": 2, "floor_z": 0.0,
         "boundary_2d": [[0, 0], [1, 0], [1, 1], [0, 1]], "holes_2d": []}
    b = {"room_id": 5, "floor_z": 0.0,
         "boundary_2d": [[1, 0], [2, 0], [2, 1], [1, 1]], "holes_2d": []}
    merged = re.merge_rooms(a, b, snap_tol_m=0.0)
    assert merged["area_m2"] == pytest.approx(2.0, abs=0.05)
    assert merged["room_id"] == 2  # keeps the smaller id


def test_merge_bridges_wall_gap():
    # Two squares separated by a 4 cm "wall" gap; snap should still fuse them.
    a = {"room_id": 1, "floor_z": 0.0,
         "boundary_2d": [[0, 0], [1, 0], [1, 1], [0, 1]], "holes_2d": []}
    b = {"room_id": 2, "floor_z": 0.0,
         "boundary_2d": [[1.04, 0], [2.04, 0], [2.04, 1], [1.04, 1]],
         "holes_2d": []}
    merged = re.merge_rooms(a, b, snap_tol_m=0.05)
    assert merged["area_m2"] == pytest.approx(2.04, abs=0.1)
    assert len(merged["boundary_2d"]) >= 4


def test_split_square_in_half():
    room = {"room_id": 3, "floor_z": 0.0,
            "boundary_2d": [[0, 0], [2, 0], [2, 2], [0, 2]], "holes_2d": []}
    a, b = re.split_room(room, [1, -1], [1, 3])  # vertical line x=1
    assert a["area_m2"] == pytest.approx(2.0, abs=0.05)
    assert b["area_m2"] == pytest.approx(2.0, abs=0.05)


def test_split_miss_raises():
    room = {"room_id": 3, "floor_z": 0.0,
            "boundary_2d": [[0, 0], [2, 0], [2, 2], [0, 2]], "holes_2d": []}
    with pytest.raises(ValueError):
        re.split_room(room, [5, 0], [5, 1])  # line misses the polygon


# --------------------------------------------------------------------------- #
# Document recompute                                                          #
# --------------------------------------------------------------------------- #
def test_recompute_totals():
    doc = {
        "total_rooms": 0, "total_area_m2": 0.0,
        "storeys": [{
            "storey_index": 1, "n_rooms": 0, "area_m2": 0.0,
            "rooms": [
                {"room_id": 1, "floor_z": 0.0,
                 "boundary_2d": [[0, 0], [2, 0], [2, 2], [0, 2]],
                 "holes_2d": []},
                {"room_id": 2, "floor_z": 0.0,
                 "boundary_2d": [[0, 0], [1, 0], [1, 1], [0, 1]],
                 "holes_2d": []},
            ],
        }],
    }
    re.recompute_totals(doc)
    assert doc["total_rooms"] == 2
    assert doc["total_area_m2"] == pytest.approx(5.0)
    assert doc["storeys"][0]["area_m2"] == pytest.approx(5.0)
    assert doc["storeys"][0]["rooms"][0]["area_m2"] == pytest.approx(4.0)


def test_subtract_holes():
    room = {"room_id": 1, "floor_z": 0.0,
            "boundary_2d": [[0, 0], [4, 0], [4, 4], [0, 4]],
            "holes_2d": [[[1, 1], [2, 1], [2, 2], [1, 2]]]}
    assert re.room_area(room, subtract_holes=False) == pytest.approx(16.0)
    assert re.room_area(room, subtract_holes=True) == pytest.approx(15.0)
