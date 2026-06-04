"""Convert a pipeline ``_rooms.json`` into editable Potree *Area* measurements.

Each room becomes one closed, area-showing Potree ``Measure`` whose markers are
the room's ``boundary_2d`` vertices lifted to the room's ``floor_z``. Loaded
into the platform's Potree viewer these are immediately editable: the user can
drag a marker (move a vertex), insert / remove markers, and the area readout
updates live. The reverse adapter (``potree_to_rooms.py``) reads the edited
result back into the ``_rooms.json`` contract.

Why this is a drop-in for the platform team
--------------------------------------------
The output objects match Potree's own ``SaveProject`` serialization
(``createMeasurementData``), so they can be consumed two ways with **no new UI
code**:

  * loop ``loadMeasurement(viewer, m)`` over the ``measurements`` array, or
  * splice the array into an existing saved ``.json`` project and ``loadProject``.

Coordinate frame
----------------
``boundary_2d`` is the raw-scan native frame (``native = centered +
world_offset``) — the exact frame the Potree octree is built in — so a vertex
``[x, y]`` maps directly to a marker ``[x, y, floor_z]`` with no transform.

Usage
-----
    python tools/rooms_to_potree.py <rooms.json> -o <project.json>
    python tools/rooms_to_potree.py <rooms.json> --measurements-only -o meas.json
    python tools/rooms_to_potree.py <rooms.json> --into <existing_project.json> -o out.json
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from segmentation import room_edit  # noqa: E402

# Stable namespace so re-exporting the same scan yields identical measurement
# uuids (lets the viewer de-dup / update in place instead of piling up copies).
_UUID_NS = uuid.UUID("6f9b1d2a-3c4e-5a6b-8c9d-0e1f2a3b4c5d")

# Per-room palette (hex), mirrors the room_map.png colors; index 0 is unused
# (region_growing reserves it for "no room").
_PALETTE = [
    "#4CAF50", "#2196F3", "#FF9800", "#9C27B0", "#F44336",
    "#00BCD4", "#FFEB3B", "#795548", "#E91E63", "#607D8B",
    "#8BC34A", "#FF5722", "#3F51B5", "#009688", "#CDDC39",
    "#673AB7", "#FFC107", "#03A9F4", "#8D6E63", "#C2185B",
]


def _hex_to_rgb01(hex_color: str):
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def room_key(scan_name: str, storey_index: int, room_id: int,
             n_storeys: int) -> str:
    """Stable identity string for a room, used to derive its measurement uuid.
    Shared by the forward and reverse adapters so edits round-trip."""
    if n_storeys > 1:
        return f"{scan_name}:s{storey_index}:r{room_id}"
    return f"{scan_name}:r{room_id}"


def measurement_uuid(scan_name: str, storey_index: int, room_id: int,
                     n_storeys: int) -> str:
    return str(uuid.uuid5(_UUID_NS, room_key(scan_name, storey_index,
                                             room_id, n_storeys)))


def _measurement_for_room(room: dict, scan_name: str, storey_index: int,
                          n_storeys: int) -> dict:
    """Build one Potree area-measurement dict for a room."""
    outer = room.get("boundary_2d")
    if not outer:
        # Legacy 3D emit -> drop z; or skip if truly empty.
        b3 = room.get("boundary_3d") or []
        outer = [[p[0], p[1]] for p in b3]
    floor_z = float(room.get("floor_z", 0.0))
    points = [[float(x), float(y), floor_z] for x, y in outer]

    room_id = int(room.get("room_id", 0))
    # Recompute area with the Potree-parity shoelace so the name matches the
    # number the viewer will show.
    area = round(room_edit.polygon_area(outer), 2)
    if n_storeys > 1:
        name = f"S{storey_index} Room {room_id} — {area} m²"
    else:
        name = f"Room {room_id} — {area} m²"

    color = _hex_to_rgb01(_PALETTE[(room_id - 1) % len(_PALETTE)])

    return {
        "uuid": measurement_uuid(scan_name, storey_index, room_id, n_storeys),
        "name": name,
        "points": points,
        "showDistances": False,
        "showCoordinates": False,
        "showArea": True,
        "closed": True,
        "showAngles": False,
        "showHeight": False,
        "showCircle": False,
        "showAzimuth": False,
        "showEdges": True,
        "color": color,
    }


def rooms_to_measurements(rooms_json: dict):
    """Return (measurements, skipped_holes_count) for a parsed rooms.json."""
    scan_name = rooms_json.get("scan_name", "scan")
    n_storeys = int(rooms_json.get("n_storeys", len(rooms_json.get("storeys", []))))
    measurements = []
    skipped_holes = 0
    for storey in rooms_json.get("storeys", []):
        s_idx = int(storey.get("storey_index", 1))
        for room in storey.get("rooms", []):
            if room.get("holes_2d"):
                skipped_holes += len(room["holes_2d"])
            measurements.append(
                _measurement_for_room(room, scan_name, s_idx, n_storeys)
            )
    return measurements, skipped_holes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rooms_json", type=Path, help="input _rooms.json")
    ap.add_argument("-o", "--out", type=Path, required=True,
                    help="output JSON path")
    ap.add_argument("--measurements-only", action="store_true",
                    help="emit just the measurements array (no project wrapper)")
    ap.add_argument("--into", type=Path, default=None,
                    help="merge measurements into an existing Potree project "
                         "JSON (replaces its 'measurements' array)")
    args = ap.parse_args(argv)

    rooms_json = json.loads(args.rooms_json.read_text())
    measurements, skipped_holes = rooms_to_measurements(rooms_json)

    if args.into is not None:
        project = json.loads(args.into.read_text())
        project["measurements"] = measurements
        out_obj = project
    elif args.measurements_only:
        out_obj = measurements
    else:
        out_obj = {
            "type": "Potree",
            "version": 1.7,
            "measurements": measurements,
        }

    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"Wrote {len(measurements)} measurement(s) -> {args.out}")
    if skipped_holes:
        print(f"Note: {skipped_holes} interior hole ring(s) not represented "
              f"(Potree's area tool has no hole support).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
