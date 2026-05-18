"""Test 3 — visual overlay of boundary_3d against the existing room map.

For each storey, produces a side-by-side figure:
  * left  — the existing _storey_<N>_room_map.png (unmodified)
  * right — boundary_3d polygons rendered from the JSON in world coords,
            with centroids, room IDs, and bbox_3d outlines overlaid

If boundary_3d traces the rooms correctly, the polygons on the right
should match the colored regions on the left in both shape and position
(modulo a small padding/aspect difference between the two renderings).

Output PNGs land next to the source JSON, named
    <scan>_storey_<N>_boundary_overlay.png

Usage:
    python3 tests/visualize_boundary_3d.py <path-to-rooms.json>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon


# Same palette as _save_room_map for visual consistency.
ROOM_COLORS = [
    "#4CAF50", "#2196F3", "#FF9800", "#9C27B0", "#F44336",
    "#00BCD4", "#FFEB3B", "#795548", "#E91E63", "#607D8B",
    "#8BC34A", "#FF5722", "#3F51B5", "#009688", "#CDDC39",
    "#673AB7", "#FFC107", "#03A9F4", "#8D6E63", "#C2185B",
]


def detect_vertical_axis(ring, floor_z, tol=1e-3):
    """Identify which axis index (0, 1, 2) is constant across the ring."""
    for axis in (0, 1, 2):
        if all(abs(p[axis] - floor_z) <= tol for p in ring):
            return axis
    raise ValueError(f"no axis matches floor_z={floor_z}")


def horizontal_xy(ring, vertical_axis):
    """Project to (h0, h1) — the two non-vertical axes in original order."""
    h_axes = [a for a in (0, 1, 2) if a != vertical_axis]
    return [(p[h_axes[0]], p[h_axes[1]]) for p in ring]


def find_storey_png(json_path, scan_name, storey_index):
    """Locate <scan>_storey_<N>_room_map.png next to the JSON."""
    candidate = json_path.parent / f"{scan_name}_storey_{storey_index}_room_map.png"
    return candidate if candidate.exists() else None


def render_storey(storey, scan_name, json_path):
    """Build a side-by-side comparison figure for one storey. Returns the
    output PNG path (or None if no rooms / no source map to compare)."""
    s_idx = storey.get("storey_index", "?")
    rooms = storey.get("rooms", [])
    if not rooms:
        print(f"Storey {s_idx}: no rooms, skipping")
        return None

    png_path = find_storey_png(json_path, scan_name, s_idx)
    has_source_png = png_path is not None
    if not has_source_png:
        print(f"Storey {s_idx}: no room map PNG found, rendering polygons only")

    # Bounds for the polygon panel (gather across all rooms in the storey).
    xs_all, ys_all = [], []
    polygons = []  # list of (room_id, area, outer_xy, holes_xy, centroid, bbox_min, bbox_max, is_outdoor)
    for room in rooms:
        boundary = room.get("boundary_3d") or []
        if len(boundary) < 4:
            print(f"  Room {room['room_id']}: boundary too short, skipping")
            continue
        try:
            v_axis = detect_vertical_axis(boundary, room["floor_z"])
        except ValueError as e:
            print(f"  Room {room['room_id']}: {e}, skipping")
            continue
        outer = horizontal_xy(boundary, v_axis)
        holes = [
            horizontal_xy(h, v_axis) for h in room.get("holes_3d") or []
        ]
        polygons.append((
            room["room_id"],
            room["area_m2"],
            outer,
            holes,
            tuple(room["centroid"]),
            tuple(room["bbox_min"]),
            tuple(room["bbox_max"]),
            bool(room.get("is_outdoor", False)),
        ))
        for x, y in outer:
            xs_all.append(x)
            ys_all.append(y)

    if not polygons:
        print(f"Storey {s_idx}: no valid polygons, skipping")
        return None

    # Set up the figure.
    if has_source_png:
        fig, (ax_src, ax_poly) = plt.subplots(1, 2, figsize=(20, 10))
        img = mpimg.imread(str(png_path))
        ax_src.imshow(img)
        ax_src.set_title(f"Existing room map — storey {s_idx}", fontsize=12)
        ax_src.set_xticks([])
        ax_src.set_yticks([])
    else:
        fig, ax_poly = plt.subplots(1, 1, figsize=(10, 10))

    # Compute extent with a small margin so polygon edges aren't clipped.
    margin = max(0.5, 0.05 * (max(max(xs_all) - min(xs_all),
                                  max(ys_all) - min(ys_all))))
    xlim = (min(xs_all) - margin, max(xs_all) + margin)
    ylim = (min(ys_all) - margin, max(ys_all) + margin)

    for i, (rid, area, outer, holes, centroid, bbmin, bbmax, is_outdoor) in enumerate(polygons):
        color = ROOM_COLORS[i % len(ROOM_COLORS)]

        # Filled polygon for the room body
        ax_poly.add_patch(MplPolygon(
            outer, closed=True, facecolor=color, alpha=0.45,
            edgecolor=color, linewidth=0.5,
        ))
        # Outline on top for emphasis
        xs, ys = zip(*outer)
        ax_poly.plot(xs, ys, color=color, linewidth=1.8)

        # Hole rings (cut-outs) — rare, but render if present
        for hxy in holes:
            ax_poly.add_patch(MplPolygon(
                hxy, closed=True, facecolor="white", alpha=0.9,
                edgecolor="red", linewidth=1.2, linestyle="--",
            ))

        # bbox_3d rectangle (the old corners_3d) for comparison
        bx = [bbmin[0], bbmax[0], bbmax[0], bbmin[0], bbmin[0]]
        by = [bbmin[1], bbmin[1], bbmax[1], bbmax[1], bbmin[1]]
        ax_poly.plot(bx, by, color="black", linewidth=0.8,
                     linestyle=":", alpha=0.6)

        # Centroid + label
        ax_poly.plot(*centroid, marker="o", color="black",
                     markersize=4, markerfacecolor="white",
                     markeredgewidth=1.2)
        mark = " *" if is_outdoor else ""
        ax_poly.annotate(
            f"R{rid}\n{area:.1f} m²{mark}",
            xy=centroid, ha="center", va="center",
            fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2",
                      facecolor="white", alpha=0.7, edgecolor="none"),
        )

    ax_poly.set_xlim(xlim)
    ax_poly.set_ylim(ylim)
    ax_poly.set_aspect("equal", adjustable="box")
    ax_poly.grid(True, alpha=0.25, linewidth=0.5)
    ax_poly.set_title(
        f"boundary_3d polygons — storey {s_idx}\n"
        f"dotted = bbox_3d   solid = boundary_3d",
        fontsize=12,
    )
    ax_poly.set_xlabel("world X (m)")
    ax_poly.set_ylabel("world Y (m)")

    fig.suptitle(
        f"{scan_name} — Test 3 (visual overlay)",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout()

    out_path = json_path.parent / f"{scan_name}_storey_{s_idx}_boundary_overlay.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Storey {s_idx}: wrote {out_path}")
    return out_path


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    json_path = Path(sys.argv[1])
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    scan_name = doc.get("scan_name", "scan")
    storeys = doc.get("storeys", [])
    print(f"Scan: {scan_name}  storeys: {len(storeys)}")

    outputs = []
    for storey in storeys:
        out = render_storey(storey, scan_name, json_path)
        if out is not None:
            outputs.append(out)

    print()
    print(f"Wrote {len(outputs)} overlay figure(s):")
    for p in outputs:
        print(f"  {p}")


if __name__ == "__main__":
    main()
