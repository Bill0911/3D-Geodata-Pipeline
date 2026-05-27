"""Render side-by-side PNG: original vs simplified room polygons, per storey."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from shapely.geometry import Polygon

IN = Path("/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/office/result/office_bill_clearer_version_rooms.json")
OUT = IN.with_name("boundary_simplify_comparison.png")
TOL = 0.05  # meters


def simplify_ring(ring_xyz, tol):
    if len(ring_xyz) < 4:
        return ring_xyz
    xy = [(p[0], p[1]) for p in ring_xyz]
    poly = Polygon(xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.is_empty or poly.geom_type != "Polygon":
            return ring_xyz
    simp = poly.simplify(tol, preserve_topology=True)
    if simp.is_empty or simp.geom_type != "Polygon":
        return ring_xyz
    return [[x, y, ring_xyz[0][2]] for x, y in list(simp.exterior.coords)[:-1]]


def draw_room(ax, room, simplified, color):
    outer = room["boundary_3d"]
    holes = room.get("holes_3d", [])
    if simplified:
        outer = simplify_ring(outer, TOL)
        holes = [simplify_ring(h, TOL) for h in holes]
    xy = [(p[0], p[1]) for p in outer]
    ax.add_patch(MplPoly(xy, closed=True, facecolor=color, edgecolor="black",
                          linewidth=0.8, alpha=0.35))
    # vertex dots
    xs, ys = zip(*xy)
    ax.plot(xs, ys, "o", color="black", markersize=2.0)
    for h in holes:
        hxy = [(p[0], p[1]) for p in h]
        ax.add_patch(MplPoly(hxy, closed=True, facecolor="white", edgecolor="red", linewidth=0.6))
        hxs, hys = zip(*hxy)
        ax.plot(hxs, hys, "o", color="red", markersize=1.5)
    cx, cy = room["centroid"]
    n_v = len(outer) + sum(len(h) for h in holes)
    ax.text(cx, cy, f"R{room['room_id']}\n{room['area_m2']:.1f}m²\n{n_v}v",
            ha="center", va="center", fontsize=7, weight="bold")


def main():
    data = json.loads(IN.read_text())
    storeys = data["storeys"]
    n_s = len(storeys)

    fig, axes = plt.subplots(n_s, 2, figsize=(14, 6 * n_s))
    if n_s == 1:
        axes = [axes]

    colors = ["#4C9", "#9C4", "#49C", "#C94", "#94C", "#C49"]

    for si, storey in enumerate(storeys):
        for col, (simplified, label) in enumerate([(False, "Original"), (True, f"Simplified (RDP ε={TOL}m)")]):
            ax = axes[si][col]
            total_v = 0
            for ri, room in enumerate(storey["rooms"]):
                draw_room(ax, room, simplified, colors[ri % len(colors)])
                if simplified:
                    o = simplify_ring(room["boundary_3d"], TOL)
                    total_v += len(o) + sum(len(simplify_ring(h, TOL)) for h in room.get("holes_3d", []))
                else:
                    total_v += len(room["boundary_3d"]) + sum(len(h) for h in room.get("holes_3d", []))
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.set_title(f"Storey {storey.get('storey_index')} — {label}  ({total_v} verts)", fontsize=11)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")

    fig.suptitle(f"Room boundary simplification — {IN.name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"wrote: {OUT}")


if __name__ == "__main__":
    main()
