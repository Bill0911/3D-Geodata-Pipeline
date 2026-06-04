"""Apply the wired simplification + schema-2.0 emit to the existing rooms.json,
producing the output the pipeline would now write."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from segmentation.boundary_simplify import ring_to_2d, simplify_room_polygon
from segmentation.config import SegmentationConfig

IN = Path("/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/karolinger/result/karolinger_rooms.json")
OUT = IN.with_name(IN.stem + "_schema2.json")


def main():
    cfg = SegmentationConfig()
    data = json.loads(IN.read_text())
    new = {
        "schema_version": "2.0",
        "scan_name": data.get("scan_name"),
        "run_timestamp": data.get("run_timestamp"),
        "n_storeys": data["n_storeys"],
        "total_rooms": data["total_rooms"],
        "total_area_m2": data["total_area_m2"],
        "storeys": [],
    }
    for s in data["storeys"]:
        rooms_out = []
        for r in s["rooms"]:
            outer, holes = simplify_room_polygon(
                r["boundary_3d"], r.get("holes_3d", []),
                cfg.boundary_simplify_tolerance_m,
                cfg.boundary_orthogonal_snap_deg,
                cfg.boundary_area_tolerance,
            )
            room_out = {
                "room_id": r["room_id"],
                "region_label": r["region_label"],
                "area_m2": r["area_m2"],
                "area_grid_m2": r["area_grid_m2"],
                "area_alpha_m2": r["area_alpha_m2"],
                "is_outdoor": r["is_outdoor"],
                "centroid": r["centroid"],
                "bbox_min": r["bbox_min"],
                "bbox_max": r["bbox_max"],
                "width_m": r["width_m"],
                "depth_m": r["depth_m"],
                "floor_z": r["floor_z"],
                "bbox_3d": r["bbox_3d"],
            }
            if cfg.boundary_emit_2d:
                room_out["boundary_2d"] = ring_to_2d(outer)
                room_out["holes_2d"] = [ring_to_2d(h) for h in holes]
            else:
                room_out["boundary_3d"] = outer
                room_out["holes_3d"] = holes
            rooms_out.append(room_out)
        new["storeys"].append({
            "storey_index": s["storey_index"],
            "height_range": s.get("height_range"),
            "n_rooms": s.get("n_rooms"),
            "area_m2": s.get("area_m2"),
            "rooms": rooms_out,
        })
    OUT.write_text(json.dumps(new, indent=2))
    print(f"wrote: {OUT}")
    print(f"original bytes: {len(IN.read_bytes()):>10,}")
    print(f"new      bytes: {len(OUT.read_bytes()):>10,}  ({100*(1-len(OUT.read_bytes())/len(IN.read_bytes())):+.1f}%)")


if __name__ == "__main__":
    main()
