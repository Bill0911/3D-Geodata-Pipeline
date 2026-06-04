"""Render: room_map.png (original) | room_map.png + RDP-simplified polygon overlay.

Left panel = the pipeline's existing _room_map.png (untouched).
Right panel = same image with the *simplified* boundary_2d polygon drawn on top,
              with vertex dots to make corner survival visible.

Also writes the schema-2.0 rooms.json next to the source for inspection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPoly
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from segmentation.boundary_simplify import ring_to_2d, simplify_room_polygon
from segmentation.config import SegmentationConfig

RESULT_DIR = Path("/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/office/result")
IN_JSON = RESULT_DIR / "office_bill_clearer_version_rooms.json"
OUT_JSON = RESULT_DIR / "office_bill_clearer_version_rooms_schema2.json"
OUT_PNG = RESULT_DIR / "rdp_overlay_on_room_map.png"

COLORS = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6", "#16a085"]


def emit_schema2(data, cfg):
    """Build schema-2.0 dict exactly as the new pipeline would."""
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
            ro = {k: v for k, v in r.items() if k not in ("boundary_3d", "holes_3d")}
            ro["boundary_2d"] = ring_to_2d(outer)
            ro["holes_2d"] = [ring_to_2d(h) for h in holes]
            rooms_out.append(ro)
        new["storeys"].append({**{k: v for k, v in s.items() if k != "rooms"}, "rooms": rooms_out})
    return new


def render(orig_data, new_data):
    n_s = len(orig_data["storeys"])
    fig, axes = plt.subplots(n_s, 2, figsize=(18, 7 * n_s))
    if n_s == 1:
        axes = [axes]

    for si, (orig_s, new_s) in enumerate(zip(orig_data["storeys"], new_data["storeys"])):
        storey_idx = orig_s["storey_index"]

        # Left: original room map
        map_path = RESULT_DIR / f"office_bill_clearer_version_storey_{storey_idx}_room_map.png"
        ax_map = axes[si][0]
        if map_path.is_file():
            img = Image.open(map_path)
            # room_map.png is a 3-panel composite; show only first panel
            w, h = img.size
            img_crop = img.crop((0, 0, w // 3, h))
            ax_map.imshow(img_crop)
            ax_map.set_title(f"Storey {storey_idx} — Original Room Map\n(pipeline output, unmodified)",
                             fontsize=12, fontweight="bold")
        else:
            ax_map.text(0.5, 0.5, f"map not found:\n{map_path.name}", ha="center", va="center")
        ax_map.axis("off")

        # Right: simplified polygon overlay
        ax_poly = axes[si][1]
        total_orig_v = 0
        total_new_v = 0
        for ri, (orig_r, new_r) in enumerate(zip(orig_s["rooms"], new_s["rooms"])):
            color = COLORS[ri % len(COLORS)]
            outer = new_r["boundary_2d"]
            holes = new_r["holes_2d"]
            if not outer:
                continue
            total_orig_v += len(orig_r["boundary_3d"]) + sum(len(h) for h in orig_r.get("holes_3d", []))
            total_new_v += len(outer) + sum(len(h) for h in holes)

            ax_poly.add_patch(MplPoly(outer, closed=True, facecolor=color,
                                       edgecolor="black", linewidth=1.5, alpha=0.30))
            xs, ys = zip(*outer)
            ax_poly.plot(xs, ys, "o", color="black", markersize=3.5, zorder=4)
            for h in holes:
                if len(h) < 3:
                    continue
                ax_poly.add_patch(MplPoly(h, closed=True, facecolor="white",
                                           edgecolor="red", linewidth=1.0, zorder=5))
                hxs, hys = zip(*h)
                ax_poly.plot(hxs, hys, "o", color="red", markersize=2.5, zorder=6)
            cx, cy = orig_r["centroid"]
            ax_poly.text(cx, cy, f"R{orig_r['room_id']}\n{orig_r['area_m2']:.1f} m²\n"
                                 f"{len(orig_r['boundary_3d'])}→{len(outer)}v",
                         ha="center", va="center", fontsize=8, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                   edgecolor=color, alpha=0.9))

        ax_poly.set_aspect("equal")
        ax_poly.grid(True, alpha=0.3)
        red = 100 * (1 - total_new_v / max(total_orig_v, 1))
        ax_poly.set_title(
            f"Storey {storey_idx} — Schema 2.0 boundary_2d overlay\n"
            f"verts {total_orig_v} → {total_new_v}  ({red:.1f}% reduction)",
            fontsize=12, fontweight="bold")
        ax_poly.set_xlabel("X (m)")
        ax_poly.set_ylabel("Y (m)")

    fig.suptitle(f"Original room map vs RDP-simplified boundary — {IN_JSON.name}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"wrote: {OUT_PNG}")


def main():
    data = json.loads(IN_JSON.read_text())
    print(f"rooms.json schema_version: {data.get('schema_version')}")
    if data.get("schema_version") == "2.0":
        # Already simplified — no transform needed; render directly.
        # Reconstruct a "before" by un-simplifying isn't possible, but we can
        # still show schema-2.0 polygon over the original room map.
        # Per-storey scratch JSONs (pre-merge) won't have boundary_3d either.
        # Use the schema-2.0 data on both sides; the "before" axis becomes
        # the room_map.png itself.
        render_schema2_only(data)
        return

    cfg = SegmentationConfig()
    new = emit_schema2(data, cfg)
    OUT_JSON.write_text(json.dumps(new, indent=2))
    in_bytes = IN_JSON.stat().st_size
    out_bytes = OUT_JSON.stat().st_size
    print(f"wrote: {OUT_JSON}")
    print(f"  {in_bytes:,} bytes -> {out_bytes:,} bytes  ({100*(1-out_bytes/in_bytes):+.1f}%)")
    render(data, new)


def render_schema2_only(data):
    n_s = len(data["storeys"])
    fig, axes = plt.subplots(n_s, 2, figsize=(18, 7 * n_s))
    if n_s == 1:
        axes = [axes]

    for si, s in enumerate(data["storeys"]):
        storey_idx = s["storey_index"]
        map_path = RESULT_DIR / f"office_bill_clearer_version_storey_{storey_idx}_room_map.png"
        ax_map = axes[si][0]
        if map_path.is_file():
            img = Image.open(map_path)
            w, h = img.size
            ax_map.imshow(img.crop((0, 0, w // 3, h)))
            ax_map.set_title(f"Storey {storey_idx} — Original Room Map\n(pipeline output)",
                             fontsize=12, fontweight="bold")
        ax_map.axis("off")

        ax_poly = axes[si][1]
        total_v = 0
        for ri, r in enumerate(s["rooms"]):
            color = COLORS[ri % len(COLORS)]
            outer = r["boundary_2d"]
            holes = r.get("holes_2d", [])
            if not outer:
                continue
            total_v += len(outer) + sum(len(h) for h in holes)
            ax_poly.add_patch(MplPoly(outer, closed=True, facecolor=color,
                                       edgecolor="black", linewidth=1.5, alpha=0.30))
            xs, ys = zip(*outer)
            ax_poly.plot(xs, ys, "o", color="black", markersize=3.5, zorder=4)
            for h in holes:
                if len(h) < 3:
                    continue
                ax_poly.add_patch(MplPoly(h, closed=True, facecolor="white",
                                           edgecolor="red", linewidth=1.0, zorder=5))
                hxs, hys = zip(*h)
                ax_poly.plot(hxs, hys, "o", color="red", markersize=2.5, zorder=6)
            cx, cy = r["centroid"]
            ax_poly.text(cx, cy, f"R{r['room_id']}\n{r['area_m2']:.1f} m²\n{len(outer)}v",
                         ha="center", va="center", fontsize=8, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                   edgecolor=color, alpha=0.9))
        ax_poly.set_aspect("equal")
        ax_poly.grid(True, alpha=0.3)
        ax_poly.set_title(f"Storey {storey_idx} — Schema 2.0 boundary_2d  ({total_v} verts total)",
                          fontsize=12, fontweight="bold")
        ax_poly.set_xlabel("X (m)")
        ax_poly.set_ylabel("Y (m)")

    fig.suptitle(f"Original room map vs simplified boundary — {IN_JSON.name}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()
