"""Prototype: RDP simplification (#1) + drop-redundant-z storage (#5) on rooms.json.

Reports per-room vertex/area drift and total byte savings.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

from shapely.geometry import Polygon


def simplify_ring(ring_xyz, tolerance):
    if len(ring_xyz) < 4:
        return ring_xyz, 0.0
    xy = [(p[0], p[1]) for p in ring_xyz]
    z = ring_xyz[0][2]
    poly = Polygon(xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.is_empty or poly.geom_type != "Polygon":
            return ring_xyz, 0.0
    orig_area = poly.area
    simp = poly.simplify(tolerance, preserve_topology=True)
    if simp.is_empty or simp.geom_type != "Polygon":
        return ring_xyz, 0.0
    simp_xy = list(simp.exterior.coords)[:-1]  # drop closing dup
    simp_xyz = [[round(x, 3), round(y, 3), z] for x, y in simp_xy]
    area_drift = abs(simp.area - orig_area) / max(orig_area, 1e-9)
    return simp_xyz, area_drift


def to_2d(ring_xyz):
    return [[p[0], p[1]] for p in ring_xyz]


def process(data, tolerance, emit_2d):
    out = copy.deepcopy(data)
    stats = []
    for storey in out["storeys"]:
        for room in storey["rooms"]:
            orig_boundary = room["boundary_3d"]
            orig_holes = room.get("holes_3d", [])
            orig_vcount = len(orig_boundary) + sum(len(h) for h in orig_holes)

            new_b, drift_b = simplify_ring(orig_boundary, tolerance)
            new_holes = []
            drifts_h = []
            for h in orig_holes:
                nh, dh = simplify_ring(h, tolerance)
                new_holes.append(nh)
                drifts_h.append(dh)

            new_vcount = len(new_b) + sum(len(h) for h in new_holes)

            if emit_2d:
                room["floor_z"] = round(new_b[0][2], 3) if new_b else room.get("floor_z")
                room["boundary_2d"] = to_2d(new_b)
                room["holes_2d"] = [to_2d(h) for h in new_holes]
                del room["boundary_3d"]
                del room["holes_3d"]
            else:
                room["boundary_3d"] = new_b
                room["holes_3d"] = new_holes

            stats.append({
                "storey": storey.get("storey_index"),
                "room_id": room["room_id"],
                "area_m2": room["area_m2"],
                "orig_v": orig_vcount,
                "new_v": new_vcount,
                "reduction_pct": 100.0 * (1 - new_vcount / max(orig_vcount, 1)),
                "area_drift_outer_pct": 100.0 * drift_b,
                "area_drift_holes_pct_max": 100.0 * (max(drifts_h) if drifts_h else 0.0),
            })
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/office/result/office_bill_clearer_version_rooms.json")
    ap.add_argument("--tolerance", type=float, default=0.05, help="meters; ~grid resolution")
    ap.add_argument("--emit-2d", action="store_true", default=True)
    ap.add_argument("--no-emit-2d", dest="emit_2d", action="store_false")
    args = ap.parse_args()

    in_path = Path(args.input)
    raw = in_path.read_text()
    data = json.loads(raw)
    orig_bytes = len(raw.encode())
    orig_gz = len(gzip.compress(raw.encode()))

    # Baseline: just gzip the original, no algorithmic change
    print(f"== INPUT ==")
    print(f"  file: {in_path.name}")
    print(f"  JSON bytes:        {orig_bytes:>10,}")
    print(f"  JSON gz bytes:     {orig_gz:>10,}")

    for tol in [0.0, 0.02, 0.05, 0.10]:
        out, stats = process(data, tolerance=tol, emit_2d=args.emit_2d)
        out_str = json.dumps(out, separators=(",", ":"))
        n = len(out_str.encode())
        ng = len(gzip.compress(out_str.encode()))
        total_orig_v = sum(s["orig_v"] for s in stats)
        total_new_v = sum(s["new_v"] for s in stats)
        max_drift = max((s["area_drift_outer_pct"] for s in stats), default=0)
        max_hole_drift = max((s["area_drift_holes_pct_max"] for s in stats), default=0)
        print(f"\n== tolerance={tol}m  emit_2d={args.emit_2d} ==")
        print(f"  JSON bytes:        {n:>10,}  ({100*(1-n/orig_bytes):+.1f}% vs orig)")
        print(f"  JSON gz bytes:     {ng:>10,}  ({100*(1-ng/orig_gz):+.1f}% vs orig gz)")
        print(f"  total vertices:    {total_orig_v} -> {total_new_v}  ({100*(1-total_new_v/total_orig_v):.1f}% reduction)")
        print(f"  max outer area drift: {max_drift:.3f}%")
        print(f"  max hole  area drift: {max_hole_drift:.3f}%")
        print(f"  per-room:")
        print(f"    {'st':>3} {'rm':>3} {'area':>7} {'v_in':>5} {'v_out':>5} {'red%':>5} {'drift%':>7}")
        for s in stats:
            print(f"    {s['storey']:>3} {s['room_id']:>3} {s['area_m2']:>7.2f} {s['orig_v']:>5} {s['new_v']:>5} {s['reduction_pct']:>5.1f} {s['area_drift_outer_pct']:>7.3f}")

        # Save the tol=0.05 emit_2d variant for inspection
        if abs(tol - 0.05) < 1e-9 and args.emit_2d:
            out_path = in_path.with_name(in_path.stem + "_simplified_t05.json")
            out_path.write_text(out_str)
            print(f"  wrote: {out_path}")


if __name__ == "__main__":
    main()
