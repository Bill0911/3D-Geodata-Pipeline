"""Round-trip tests: rooms.json -> Potree measurements -> (edits) -> rooms.json.

Verifies the two adapters compose losslessly when no edit is made, and that
representative edits (expand a vertex, delete a room) are reflected in the
recomputed areas/totals.
"""
import copy
import json
from pathlib import Path

import pytest

from tools.rooms_to_potree import rooms_to_measurements, measurement_uuid
from tools.potree_to_rooms import apply_edits
from segmentation import room_edit


def _sample_rooms():
    return {
        "schema_version": "2.1",
        "scan_name": "demo",
        "run_timestamp": "t",
        "n_storeys": 1,
        "total_rooms": 2,
        "total_area_m2": 0.0,
        "world_offset": [0.0, 0.0, 0.0],
        "storeys": [{
            "storey_index": 1,
            "height_range": None,
            "n_rooms": 2,
            "area_m2": 0.0,
            "rooms": [
                {"room_id": 1, "area_m2": 4.0, "centroid": [1, 1],
                 "floor_z": -0.8,
                 "boundary_2d": [[0, 0], [2, 0], [2, 2], [0, 2]],
                 "holes_2d": []},
                {"room_id": 2, "area_m2": 1.0, "centroid": [3.5, 0.5],
                 "floor_z": -0.8,
                 "boundary_2d": [[3, 0], [4, 0], [4, 1], [3, 1]],
                 "holes_2d": []},
            ],
        }],
    }


def test_forward_emits_closed_area_measures():
    meas, skipped = rooms_to_measurements(_sample_rooms())
    assert len(meas) == 2
    assert all(m["closed"] and m["showArea"] for m in meas)
    # markers carry the floor_z in the 3rd column
    assert all(p[2] == -0.8 for p in meas[0]["points"])
    assert skipped == 0


def test_identity_roundtrip_preserves_areas():
    rooms = _sample_rooms()
    meas, _ = rooms_to_measurements(rooms)
    out = apply_edits(copy.deepcopy(rooms), meas)
    assert out["total_rooms"] == 2
    areas = {r["room_id"]: r["area_m2"]
             for r in out["storeys"][0]["rooms"]}
    # room_id is reassigned by area desc: biggest (was 4 m²) -> id 1
    assert sorted(areas.values(), reverse=True) == pytest.approx([4.0, 1.0])
    assert out["total_area_m2"] == pytest.approx(5.0)


def test_expand_vertex_increases_area():
    rooms = _sample_rooms()
    meas, _ = rooms_to_measurements(rooms)
    # Expand room 1's far corner outward: marker index 2 [2,2,z] -> [4,4,z].
    target = next(m for m in meas
                  if m["uuid"] == measurement_uuid("demo", 1, 1, 1))
    target["points"][2] = [4.0, 4.0, target["points"][2][2]]
    out = apply_edits(copy.deepcopy(rooms), meas)
    biggest = out["storeys"][0]["rooms"][0]
    assert biggest["area_m2"] > 4.0          # grew
    assert out["total_area_m2"] > 5.0


def test_delete_room_drops_it():
    rooms = _sample_rooms()
    meas, _ = rooms_to_measurements(rooms)
    # User removed room 2's measurement entirely.
    meas = [m for m in meas if m["uuid"] != measurement_uuid("demo", 1, 2, 1)]
    out = apply_edits(copy.deepcopy(rooms), meas)
    assert out["total_rooms"] == 1
    assert out["total_area_m2"] == pytest.approx(4.0)


def test_added_room_is_appended():
    rooms = _sample_rooms()
    meas, _ = rooms_to_measurements(rooms)
    meas.append({
        "uuid": "brand-new-uuid", "name": "Room 99", "closed": True,
        "showArea": True,
        "points": [[10, 10, -0.8], [13, 10, -0.8], [13, 13, -0.8],
                   [10, 13, -0.8]],
    })
    out = apply_edits(copy.deepcopy(rooms), meas)
    assert out["total_rooms"] == 3
    assert out["total_area_m2"] == pytest.approx(5.0 + 9.0)


def test_real_dataset_18_roundtrip_if_present():
    p = Path("/home/dobermann13/service/temp/storage/18/result/"
             "app_unfiltered_cut_rooms.json")
    if not p.exists():
        pytest.skip("dataset 18 not available")
    rooms = json.loads(p.read_text())
    meas, _ = rooms_to_measurements(rooms)
    out = apply_edits(copy.deepcopy(rooms), meas)
    assert out["total_rooms"] == rooms["total_rooms"]
    # Shoelace total should be within a few % of the alpha-shape headline total.
    assert out["total_area_m2"] == pytest.approx(rooms["total_area_m2"],
                                                 rel=0.05)
