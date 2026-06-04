"""Re-render `<base>_storey_<N>_room_map.png` directly from the regularized
rooms.json. Matches the visual style of the room_map.png that region_growing
emits, minus the barrier-breakdown panel (that requires raster grids that
aren't preserved in the JSON contract).

Output layout per storey, side-by-side:
  Panel 1  Filled room polygons + labels + legend  (mirrors original Panel 1
           but rendered from boundary_2d, no underlying grid raster).
  Panel 2  Schema-2.0 boundary_2d with vertex dots + per-room vertex count
           (mirrors original Panel 2 — the most relevant view for showing
           regularization quality).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


RESULT = Path(
    "/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/"
    "office/result"
)
ROOMS_JSON = RESULT / "office_bill_clearer_version_rooms.json"
BASE_NAME = "office_bill_clearer_version"

ROOM_COLORS = [
    "#E8E8E8",
    "#4CAF50", "#2196F3", "#FF9800", "#9C27B0", "#F44336",
    "#00BCD4", "#FFEB3B", "#795548", "#E91E63", "#607D8B",
    "#8BC34A", "#FF5722", "#3F51B5", "#009688", "#CDDC39",
    "#673AB7", "#FFC107", "#03A9F4", "#8D6E63", "#C2185B",
]


def render_storey(storey: dict, out_png: Path, storey_label: str):
    rooms = storey["rooms"]
    if not rooms:
        return
    total_area = sum(r["area_m2"] for r in rooms)

    all_x, all_y = [], []
    for r in rooms:
        outer = r.get("boundary_2d") or [[p[0], p[1]]
                                          for p in r.get("boundary_3d", [])]
        for x, y in outer:
            all_x.append(x); all_y.append(y)
    pad = 0.3
    xlim = (min(all_x) - pad, max(all_x) + pad)
    ylim = (min(all_y) - pad, max(all_y) + pad)

    n_colors_needed = len(rooms) + 1
    cmap_list = ROOM_COLORS[:n_colors_needed]
    while len(cmap_list) < n_colors_needed:
        cmap_list.append("#888888")

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))

    # ---- Panel 1: filled polygons + labels + legend ----
    ax = axes[0]
    for r in rooms:
        rid = r["room_id"]
        color = cmap_list[rid] if rid < len(cmap_list) else "#888888"
        outer = r.get("boundary_2d") or [[p[0], p[1]]
                                          for p in r.get("boundary_3d", [])]
        holes = r.get("holes_2d") or [[[p[0], p[1]] for p in h]
                                        for h in r.get("holes_3d", [])]
        if len(outer) < 3:
            continue
        ax.add_patch(mpatches.Polygon(outer, closed=True, facecolor=color,
                                       edgecolor="#333", linewidth=1.2,
                                       alpha=0.75))
        for h in holes:
            if len(h) < 3:
                continue
            ax.add_patch(mpatches.Polygon(h, closed=True, facecolor="white",
                                           edgecolor="red", linewidth=1.0))
        cx, cy = r["centroid"]
        outdoor_mark = " *" if r.get("is_outdoor") else ""
        ax.annotate(f"Room {rid}\n{r['area_m2']:.1f} m2{outdoor_mark}",
                    xy=(cx, cy), fontsize=10, fontweight="bold",
                    color="white", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="black",
                              alpha=0.75, edgecolor="none"))

    legend_patches = []
    for r in rooms:
        rid = r["room_id"]
        color = cmap_list[rid] if rid < len(cmap_list) else "#888888"
        label = f"Room {rid}: {r['area_m2']:.1f} m2"
        if r.get("is_outdoor"):
            label += " (outdoor)"
        legend_patches.append(mpatches.Patch(color=color, label=label))
    n_legend_cols = max(1, min(3, len(legend_patches) // 6 + 1))
    ax.legend(handles=legend_patches, loc="upper left",
              bbox_to_anchor=(0, -0.02), borderaxespad=0,
              ncol=n_legend_cols, fontsize=8,
              framealpha=0.9, title=f"Total: {total_area:.1f} m2",
              title_fontsize=9)

    sx = xlim[0] + 0.2
    sy = ylim[0] + 0.15
    ax.plot([sx, sx + 1.0], [sy, sy], "k-", linewidth=3)
    ax.text(sx + 0.5, sy + 0.05, "1 m", ha="center", fontsize=8,
            fontweight="bold")

    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xlabel("X (m)", fontsize=10)
    ax.set_ylabel("Y (m)", fontsize=10)
    ax.set_title(f"Room Map -- {BASE_NAME}_{storey_label}\n"
                 f"{len(rooms)} rooms | Total: {total_area:.1f} m2",
                 fontsize=12, fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25, linewidth=0.5)

    # ---- Panel 2: boundary_2d with vertex dots ----
    ax2 = axes[1]
    total_v = 0
    for r in rooms:
        rid = r["room_id"]
        color = cmap_list[rid] if rid < len(cmap_list) else "#888888"
        outer = r.get("boundary_2d") or [[p[0], p[1]]
                                          for p in r.get("boundary_3d", [])]
        holes = r.get("holes_2d") or [[[p[0], p[1]] for p in h]
                                        for h in r.get("holes_3d", [])]
        if len(outer) < 3:
            continue
        total_v += len(outer) + sum(len(h) for h in holes)
        ax2.add_patch(mpatches.Polygon(outer, closed=True, facecolor=color,
                                        edgecolor="black", linewidth=1.4,
                                        alpha=0.35))
        xs, ys = zip(*outer)
        ax2.plot(xs, ys, "o", color="black", markersize=4.5, zorder=4)
        for h in holes:
            if len(h) < 3:
                continue
            ax2.add_patch(mpatches.Polygon(h, closed=True, facecolor="white",
                                            edgecolor="red", linewidth=1.0,
                                            zorder=5))
            hxs, hys = zip(*h)
            ax2.plot(hxs, hys, "o", color="red", markersize=3.0, zorder=6)
        cx, cy = r["centroid"]
        ax2.annotate(f"R{rid}\n{r['area_m2']:.1f} m2\n{len(outer)}v",
                     xy=(cx, cy), fontsize=9, fontweight="bold",
                     color="black", ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                               alpha=0.9, edgecolor=color, linewidth=1.4),
                     zorder=7)

    ax2.set_xlim(*xlim); ax2.set_ylim(*ylim)
    ax2.set_xlabel("X (m)", fontsize=10)
    ax2.set_ylabel("Y (m)", fontsize=10)
    ax2.set_title(f"Schema 2.0 boundary_2d (regularized)  --  "
                  f"{total_v} vertices total",
                  fontsize=12, fontweight="bold")
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.25, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"wrote: {out_png}  ({total_v} verts)")


def main():
    data = json.loads(ROOMS_JSON.read_text())
    for storey in data["storeys"]:
        sidx = storey["storey_index"]
        label = f"storey_{sidx}"
        out = RESULT / f"{BASE_NAME}_{label}_room_map_regularized.png"
        render_storey(storey, out, label)


if __name__ == "__main__":
    main()
