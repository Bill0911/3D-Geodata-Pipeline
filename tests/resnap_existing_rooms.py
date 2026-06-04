"""Test the hybrid line-regularizer on the already-emitted office rooms.json.

Compares four configurations on the same baseline (the original RDP-only
output that was stored as *.pre_snap.json):

  A.  RDP ε=5cm, snap=0°                  (original)
  B.  RDP ε=5cm, snap=8°                  (legacy snap-only — no-op on
                                           find_contours staircase)
  C.  RDP ε=5cm + regularizer default     (band=10cm, min_line=30cm, snap=8°)
  D.  RDP ε=5cm + regularizer tighter     (band=15cm, min_line=50cm, snap=8°)

Reports per-room vertex counts and max area drift. Re-writes rooms.json with
config C (the production default we just wired). Renders comparison PNG.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from segmentation.boundary_simplify import ring_to_2d, simplify_room_polygon
from segmentation.config import SegmentationConfig


RESULT = Path(
    "/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/"
    "office/result"
)
ROOMS_JSON = RESULT / "office_bill_clearer_version_rooms.json"
BACKUP = ROOMS_JSON.with_suffix(".pre_snap.json")
SWEEP_PNG = RESULT / "boundary_regularize_comparison.png"

CONFIGS = [
    {
        "label": "A. ε=5cm  snap=0°  (baseline)",
        "kwargs": dict(tolerance_m=0.05, snap_deg=0.0,
                       regularize_enabled=False),
    },
    {
        "label": "B. ε=5cm  snap=8°  (legacy)",
        "kwargs": dict(tolerance_m=0.05, snap_deg=8.0,
                       regularize_enabled=False),
    },
    {
        "label": "C. ε=5cm + regularize (production default)",
        "kwargs": dict(tolerance_m=0.05, snap_deg=0.0,
                       regularize_enabled=True,
                       regularize_inlier_band_m=0.15,
                       regularize_angle_tol_deg=12.0,
                       regularize_min_line_length_m=0.50,
                       regularize_snap_deg=12.0),
    },
    {
        "label": "D. ε=5cm + regularize (aggressive)",
        "kwargs": dict(tolerance_m=0.05, snap_deg=0.0,
                       regularize_enabled=True,
                       regularize_inlier_band_m=0.25,
                       regularize_angle_tol_deg=15.0,
                       regularize_min_line_length_m=0.80,
                       regularize_snap_deg=15.0),
    },
]


def to_3d(ring_2d, z):
    return [[float(x), float(y), float(z)] for x, y in ring_2d]


def run_config(rooms, cfg, kwargs):
    out = []
    total_verts = 0
    max_drift = 0.0
    from shapely.geometry import Polygon
    for r in rooms:
        outer_3d = to_3d(r["outer_2d"], r["floor_z"])
        holes_3d = [to_3d(h, r["floor_z"]) for h in r["holes_2d"]]
        outer_s, holes_s = simplify_room_polygon(
            outer_3d, holes_3d,
            area_tol=cfg.boundary_area_tolerance,
            **kwargs,
        )
        outer_xy = np.array(ring_to_2d(outer_s))
        holes_xy = [np.array(ring_to_2d(h)) for h in holes_s]
        total_verts += len(outer_xy) + sum(len(h) for h in holes_xy)
        try:
            a_in = Polygon(r["outer_2d"]).area
            a_out = Polygon(outer_xy).area
            drift = abs(a_out - a_in) / max(a_in, 1e-9)
            max_drift = max(max_drift, drift)
        except Exception:
            pass
        out.append({
            "room_id": r["room_id"],
            "storey": r["storey"],
            "area": r["area_m2"],
            "outer": outer_xy,
            "holes": holes_xy,
        })
    return out, total_verts, max_drift


def main():
    cfg = SegmentationConfig()
    src = BACKUP if BACKUP.exists() else ROOMS_JSON
    data = json.loads(src.read_text())
    print(f"reading baseline from: {src.name}")

    baseline_rooms = []
    for storey in data["storeys"]:
        for room in storey["rooms"]:
            baseline_rooms.append({
                "storey": storey["storey_index"],
                "room_id": room["room_id"],
                "area_m2": room["area_m2"],
                "floor_z": room["floor_z"],
                "outer_2d": room["boundary_2d"],
                "holes_2d": room.get("holes_2d", []),
            })

    results = []
    print()
    print(f"{'config':<40}{'verts':>8}{'max Δarea':>12}")
    for c in CONFIGS:
        polys, verts, drift = run_config(baseline_rooms, cfg, c["kwargs"])
        print(f"{c['label']:<40}{verts:>8}{100*drift:>10.2f}%")
        results.append((c["label"], polys, verts, drift, c["kwargs"]))

    # Per-room breakdown for the production default (config C)
    print()
    print("per-room counts under config C (regularize default):")
    polys_c = results[2][1]
    for r in polys_c:
        v = len(r["outer"]) + sum(len(h) for h in r["holes"])
        print(f"  storey {r['storey']} room {r['room_id']:>2}  "
              f"{r['area']:>6.2f} m²  verts {v:>3}")

    # ---- side-by-side render ----
    storeys = sorted({r["storey"] for r in baseline_rooms})
    n_cols = len(CONFIGS)
    n_rows = len(storeys)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.0 * n_cols, 4.0 * n_rows),
                             squeeze=False)
    for row, sidx in enumerate(storeys):
        for col, (label, polys, total_v, drift, _) in enumerate(results):
            ax = axes[row][col]
            rooms_here = [r for r in polys if r["storey"] == sidx]
            colors = plt.cm.tab10(np.linspace(0, 1, len(rooms_here)))
            v_here = 0
            for r, c in zip(rooms_here, colors):
                outer = r["outer"]
                if len(outer) >= 2:
                    closed = np.vstack([outer, outer[:1]])
                    ax.plot(closed[:, 0], closed[:, 1], "-o", color=c,
                            ms=4, lw=1.4)
                    ax.fill(closed[:, 0], closed[:, 1], color=c, alpha=0.15)
                    v_here += len(outer)
                for h in r["holes"]:
                    if len(h) >= 2:
                        ch = np.vstack([h, h[:1]])
                        ax.plot(ch[:, 0], ch[:, 1], "-o", color="black",
                                ms=3, lw=1.0)
                        v_here += len(h)
                cx, cy = outer.mean(axis=0)
                ax.text(cx, cy, f"R{r['room_id']}\n{r['area']:.1f} m²",
                        ha="center", va="center", fontsize=8)
            ax.set_aspect("equal")
            ax.set_title(f"S{sidx}  {label}\n{v_here} verts  Δ≤{100*drift:.1f}%",
                         fontsize=9)
            ax.grid(alpha=0.25)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(SWEEP_PNG, dpi=140)
    print(f"\nwrote: {SWEEP_PNG}")

    # ---- re-emit rooms.json with config C (production default) ----
    polys_c = results[2][1]
    by_key = {(r["storey"], r["room_id"]): r for r in polys_c}
    for storey in data["storeys"]:
        for room in storey["rooms"]:
            r = by_key[(storey["storey_index"], room["room_id"])]
            room["boundary_2d"] = [[float(x), float(y)]
                                   for x, y in r["outer"].tolist()]
            room["holes_2d"] = [[[float(x), float(y)] for x, y in h.tolist()]
                                for h in r["holes"]]
    ROOMS_JSON.write_text(json.dumps(data, indent=2))
    print(f"wrote: {ROOMS_JSON}")
    print(f"bytes: backup {len(BACKUP.read_bytes()):>7,}  "
          f"->  emit {len(ROOMS_JSON.read_bytes()):>7,}  "
          f"({100*(1-len(ROOMS_JSON.read_bytes())/len(BACKUP.read_bytes())):+.1f}%)")


if __name__ == "__main__":
    main()
