"""Demo: what a single room looks like in schema 1.0 vs schema 2.0 emit.

Builds a synthetic dense room boundary (grid-traced, like region_growing
actually produces), runs it through the wired simplify_room_polygon, and
prints the room dict in both shapes for side-by-side comparison."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from segmentation.boundary_simplify import ring_to_2d, simplify_room_polygon
from segmentation.config import SegmentationConfig


def synth_room_boundary(grid_res=0.048, floor_z=-2.186):
    """A 5 x 4 m room with a 0.9 m door cutout, traced at grid resolution."""
    pts = []
    x0, y0, w, h = 0.0, 0.0, 5.0, 4.0
    # bottom edge L->R
    x = x0
    while x <= x0 + w:
        pts.append([round(x, 3), round(y0, 3), floor_z]); x += grid_res
    # right edge bottom-up
    y = y0
    while y <= y0 + h:
        pts.append([round(x0 + w, 3), round(y, 3), floor_z]); y += grid_res
    # top edge R->L  (with a 0.9 m door notch in the middle going down 0.05 m)
    x = x0 + w
    while x >= x0:
        if 2.0 <= x <= 2.9:
            pts.append([round(x, 3), round(y0 + h - 0.05, 3), floor_z])
        else:
            pts.append([round(x, 3), round(y0 + h, 3), floor_z])
        x -= grid_res
    # left edge top-down
    y = y0 + h
    while y >= y0:
        pts.append([round(x0, 3), round(y, 3), floor_z]); y -= grid_res
    return pts


def main():
    cfg = SegmentationConfig()
    boundary_3d = synth_room_boundary()
    holes_3d = []

    outer_s, holes_s = simplify_room_polygon(
        boundary_3d, holes_3d,
        cfg.boundary_simplify_tolerance_m,
        cfg.boundary_orthogonal_snap_deg,
        cfg.boundary_area_tolerance,
    )

    base = {
        "room_id": 1,
        "region_label": 1,
        "area_m2": 19.95,
        "area_grid_m2": 19.92,
        "area_alpha_m2": 19.95,
        "is_outdoor": False,
        "centroid": [2.5, 2.0],
        "bbox_min": [0.0, 0.0],
        "bbox_max": [5.0, 4.0],
        "width_m": 5.0,
        "depth_m": 4.0,
        "floor_z": -2.186,
        "bbox_3d": [
            [0.0, 0.0, -2.186], [0.0, 4.0, -2.186],
            [5.0, 4.0, -2.186], [5.0, 0.0, -2.186],
        ],
    }

    schema1 = {**base, "boundary_3d": boundary_3d, "holes_3d": holes_3d}
    schema2 = {**base,
               "boundary_2d": ring_to_2d(outer_s),
               "holes_2d":   [ring_to_2d(h) for h in holes_s]}

    s1 = json.dumps(schema1, indent=2)
    s2 = json.dumps(schema2, indent=2)

    out_dir = Path(__file__).parent / "demo_out"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "room_schema1.json").write_text(s1)
    (out_dir / "room_schema2.json").write_text(s2)

    print("=" * 70)
    print(f"  schema 1.0 boundary_3d verts:  {len(boundary_3d):>4}")
    print(f"  schema 2.0 boundary_2d verts:  {len(schema2['boundary_2d']):>4}")
    print(f"  reduction:                     {100*(1-len(schema2['boundary_2d'])/len(boundary_3d)):.1f}%")
    print(f"  bytes (schema 1.0):            {len(s1):>6,}")
    print(f"  bytes (schema 2.0):            {len(s2):>6,}  ({100*(1-len(s2)/len(s1)):+.1f}%)")
    print("=" * 70)
    print()
    print("─── schema 2.0 room (full, as the new code emits it) ───")
    print(s2)
    print()
    print("─── schema 2.0 boundary_2d first 10 verts (full ring above) ───")
    for p in schema2["boundary_2d"][:10]:
        print(f"  {p}")
    print(f"  ... ({len(schema2['boundary_2d'])} total)")
    print()
    print("─── for contrast, schema 1.0 boundary_3d first 10 verts ───")
    for p in boundary_3d[:10]:
        print(f"  {p}")
    print(f"  ... ({len(boundary_3d)} total)")


if __name__ == "__main__":
    main()
