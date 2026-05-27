"""Preview the new 3-panel room_map.png layout against the live office JSON.

Builds: [original map png crop] | [new schema-2.0 boundary_2d panel] |
        [original barrier panel crop]
Uses the existing room_map.png to crop the unchanged left and right panels
so the preview matches what the pipeline will emit after the next run.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image

RESULT = Path("/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/office/result")
JSON = RESULT / "office_bill_clearer_version_rooms.json"
OUT = RESULT / "new_room_map_preview.png"

COLORS = ['#E8E8E8',
          '#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#F44336',
          '#00BCD4', '#FFEB3B', '#795548', '#E91E63', '#607D8B']


def main():
    data = json.loads(JSON.read_text())
    n_s = len(data["storeys"])
    fig, axes = plt.subplots(n_s, 3, figsize=(30, 10 * n_s))
    if n_s == 1:
        axes = [axes]

    for si, s in enumerate(data["storeys"]):
        idx = s["storey_index"]
        map_path = RESULT / f"office_bill_clearer_version_storey_{idx}_room_map.png"

        # Crop original 3-panel image into panels 0 and 2
        if map_path.is_file():
            img = Image.open(map_path)
            w, h = img.size
            pw = w // 3
            axes[si][0].imshow(img.crop((0, 0, pw, h)))
            axes[si][2].imshow(img.crop((2 * pw, 0, w, h)))
        for col in (0, 2):
            axes[si][col].axis("off")
        axes[si][0].set_title(f"Storey {idx} — Room Map", fontsize=12, fontweight="bold")
        axes[si][2].set_title(f"Storey {idx} — Barrier Breakdown", fontsize=12, fontweight="bold")

        ax = axes[si][1]
        all_x, all_y = [], []
        total_v = 0
        for r in s["rooms"]:
            rid = r["room_id"]
            color = COLORS[rid] if rid < len(COLORS) else "#888888"
            outer = r.get("boundary_2d", [])
            holes = r.get("holes_2d", [])
            if not outer:
                continue
            total_v += len(outer) + sum(len(h) for h in holes)
            ax.add_patch(mpatches.Polygon(outer, closed=True, facecolor=color,
                                          edgecolor='black', linewidth=1.2, alpha=0.35))
            xs, ys = zip(*outer); all_x += xs; all_y += ys
            ax.plot(xs, ys, 'o', color='black', markersize=2.8, zorder=4)
            for h in holes:
                if len(h) < 3: continue
                ax.add_patch(mpatches.Polygon(h, closed=True, facecolor='white',
                                              edgecolor='red', linewidth=1.0, zorder=5))
                hxs, hys = zip(*h)
                ax.plot(hxs, hys, 'o', color='red', markersize=2.0, zorder=6)
            cx, cy = r['centroid']
            ax.annotate(f"R{rid}\n{r['area_m2']:.1f} m2\n{len(outer)}v",
                        xy=(cx, cy), fontsize=8, fontweight='bold',
                        ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                  alpha=0.85, edgecolor=color, linewidth=1.2),
                        zorder=7)
        if all_x:
            mx = (max(all_x) - min(all_x)) * 0.05
            my = (max(all_y) - min(all_y)) * 0.05
            ax.set_xlim(min(all_x) - mx, max(all_x) + mx)
            ax.set_ylim(min(all_y) - my, max(all_y) + my)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2, linewidth=0.5)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_title(f"Schema 2.0 boundary_2d (RDP)  --  {total_v} vertices total",
                     fontsize=12, fontweight='bold')

    fig.suptitle("PREVIEW: new _room_map.png layout (map | boundary_2d | barriers)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote: {OUT}")


if __name__ == "__main__":
    main()
