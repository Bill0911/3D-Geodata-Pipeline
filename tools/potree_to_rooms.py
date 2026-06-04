"""Fold user edits made in the Potree viewer back into the ``_rooms.json`` contract.

This is the return leg of the round trip started by ``rooms_to_potree.py``. The
user drags / inserts / removes vertices (and may delete whole rooms or draw new
ones) on the editable Potree area measurements; the platform saves the project
(or just the measurements array); this script rewrites ``_rooms.json`` so the
stored geometry and areas match what the user produced.

Matching strategy
-----------------
The original ``_rooms.json`` is used as a template (it carries scan name,
storey structure, ``world_offset``, run timestamp). Edited measurements are
matched to template rooms by the **stable measurement uuid** derived from
``scan_name`` + storey + ``room_id`` (see ``rooms_to_potree.measurement_uuid``).

  * matched   -> room's ``boundary_2d`` / ``floor_z`` updated from the markers
  * missing   -> user deleted that room; it is dropped
  * new uuid  -> user added a room; appended with a fresh ``room_id`` (storey
                 inferred from the measurement name's ``Sx`` prefix, else 1)

Areas, centroids and the per-storey / document totals are recomputed with the
Potree-parity shoelace via :mod:`segmentation.room_edit`, so the saved numbers
equal what the viewer displayed.

Usage
-----
    python tools/potree_to_rooms.py --template <orig_rooms.json> \
        --edited <project_or_measurements.json> -o <new_rooms.json>
"""
from __future__ import annotations

import argparse
import json
import re as _re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from segmentation import room_edit  # noqa: E402
from tools.rooms_to_potree import measurement_uuid  # noqa: E402


def _load_measurements(edited: dict | list) -> list:
    """Accept either a full Potree project ({'measurements': [...]}) or a bare
    measurements array."""
    if isinstance(edited, list):
        return edited
    if isinstance(edited, dict) and "measurements" in edited:
        return edited["measurements"]
    raise ValueError("edited file is neither a Potree project nor a "
                     "measurements array")


def _markers_to_boundary(points: list):
    """Potree markers [[x,y,z],...] -> (boundary_2d [[x,y],...], floor_z)."""
    boundary = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in points]
    z_vals = [float(p[2]) for p in points if len(p) > 2]
    floor_z = round(sum(z_vals) / len(z_vals), 3) if z_vals else 0.0
    return boundary, floor_z


_STOREY_RE = _re.compile(r"^S(\d+)\b", _re.IGNORECASE)


def _storey_from_name(name: str) -> int:
    m = _STOREY_RE.match(name or "")
    return int(m.group(1)) if m else 1


def apply_edits(template: dict, measurements: list) -> dict:
    """Return a new rooms.json dict with the edited geometry folded in."""
    scan_name = template.get("scan_name", "scan")
    n_storeys = int(template.get("n_storeys", len(template.get("storeys", []))))

    # uuid -> (storey_index, room_id) from the template, recomputed the same
    # way the forward adapter did.
    uuid_index = {}
    for storey in template.get("storeys", []):
        s_idx = int(storey.get("storey_index", 1))
        for room in storey.get("rooms", []):
            rid = int(room.get("room_id", 0))
            uuid_index[measurement_uuid(scan_name, s_idx, rid, n_storeys)] = \
                (s_idx, rid)

    # Map storeys by index for quick lookup; preserve their scalar metadata.
    storeys_by_idx = {int(s.get("storey_index", 1)): s
                      for s in template.get("storeys", [])}
    # Reset each storey's room list; we rebuild it from the edited set.
    new_rooms_by_storey = {idx: [] for idx in storeys_by_idx}

    # Track the next free room_id per storey for newly added measurements.
    max_rid = {idx: max((int(r.get("room_id", 0))
                         for r in s.get("rooms", [])), default=0)
               for idx, s in storeys_by_idx.items()}

    for meas in measurements:
        if not meas.get("closed", False):
            continue  # non-closed measures are distances/profiles, not rooms
        pts = meas.get("points", [])
        if len(pts) < 3:
            continue
        boundary, floor_z = _markers_to_boundary(pts)

        match = uuid_index.get(meas.get("uuid"))
        if match is not None:
            s_idx, rid = match
            template_room = next(
                r for r in storeys_by_idx[s_idx]["rooms"]
                if int(r.get("room_id", 0)) == rid
            )
            room = dict(template_room)  # preserve extra fields
        else:
            s_idx = _storey_from_name(meas.get("name", ""))
            if s_idx not in storeys_by_idx:
                s_idx = next(iter(storeys_by_idx)) if storeys_by_idx else 1
                storeys_by_idx.setdefault(s_idx, {"storey_index": s_idx,
                                                  "height_range": None,
                                                  "rooms": []})
                new_rooms_by_storey.setdefault(s_idx, [])
                max_rid.setdefault(s_idx, 0)
            max_rid[s_idx] += 1
            rid = max_rid[s_idx]
            room = {"region_label": -1}

        room["room_id"] = rid
        room["boundary_2d"] = boundary
        room["holes_2d"] = room.get("holes_2d", [])
        room["floor_z"] = floor_z
        room_edit.recompute_room(room)
        new_rooms_by_storey[s_idx].append(room)

    # Rebuild the document, dropping empty storeys' rooms but keeping structure.
    out = dict(template)
    out_storeys = []
    for s_idx in sorted(storeys_by_idx):
        storey = dict(storeys_by_idx[s_idx])
        rooms = sorted(new_rooms_by_storey.get(s_idx, []),
                       key=lambda r: r["area_m2"], reverse=True)
        # Renumber room_id 1..N by area (matches region_growing's convention).
        for new_id, r in enumerate(rooms, start=1):
            r["room_id"] = new_id
        storey["rooms"] = rooms
        out_storeys.append(storey)
    out["storeys"] = out_storeys
    room_edit.recompute_totals(out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", type=Path, required=True,
                    help="the original _rooms.json (structure + metadata)")
    ap.add_argument("--edited", type=Path, required=True,
                    help="edited Potree project JSON or measurements array")
    ap.add_argument("-o", "--out", type=Path, required=True,
                    help="output _rooms.json")
    args = ap.parse_args(argv)

    template = json.loads(args.template.read_text())
    measurements = _load_measurements(json.loads(args.edited.read_text()))
    result = apply_edits(template, measurements)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {result['total_rooms']} room(s), "
          f"total {result['total_area_m2']} m² -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
