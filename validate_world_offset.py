"""
validate_world_offset.py — prove the baked world_offset puts rooms.json
coordinates in the raw scan's native frame (the frame the backend renders).

Ground truth = the LAZ produced by the backend's lcc2las.py. That converter
copies the LCC's raw float32 XYZ with zero transform, so the LAZ frame is
exactly the native frame our world_offset reconstructs. If the rooms overlay
the cloud footprint WITH the offset (baked) and fall OFF it WITHOUT, the
offset is correct in the backend's own coordinate system.

Run from the repo root on WINDOWS (needs laspy + matplotlib):

    python validate_world_offset.py

Edit LAZ_PATH / ROOMS_JSON below if your files live elsewhere. The LAZ and the
rooms.json MUST come from the same scan (same office_bill_clearer_version LCC).
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath

# ── Inputs ──────────────────────────────────────────────────────────────────
LAZ_PATH   = r"C:\Users\dober\Desktop\office\office_bill_clearer_version.laz"
ROOMS_JSON = (r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542"
              r"\office\result\office_bill_clearer_version_rooms.json")
OUT_PNG    = "world_offset_validation.png"
MAX_PLOT_PTS = 300_000   # subsample for the scatter only
# ─────────────────────────────────────────────────────────────────────────────


def load_cloud(path):
    """Return (N,3) float64 XYZ in the file's native frame."""
    import laspy
    las = laspy.read(path)
    return np.vstack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).T


def detect_axes(xyz):
    """Vertical = smallest-range axis (same rule as the pipeline). Returns
    (vertical_idx, [horiz0, horiz1] ascending)."""
    rng = xyz.max(axis=0) - xyz.min(axis=0)
    v = int(np.argmin(rng))
    h = [i for i in range(3) if i != v]
    return v, h


def collect_rings(rooms_json):
    """Yield (room_id, area_m2, outer_ring_2d) for every room. Works for both
    boundary_2d (schema 2.x) and boundary_3d (legacy) layouts."""
    d = json.load(open(rooms_json))
    wo = d.get("world_offset", [0, 0, 0])
    rooms = []
    storeys = d.get("storeys", [{"rooms": d.get("rooms", [])}])
    for s in storeys:
        for r in s.get("rooms", []):
            if r.get("boundary_2d"):
                ring = np.asarray(r["boundary_2d"], dtype=float)
            elif r.get("boundary_3d"):
                # drop the vertical column → keep the two horizontal ones
                b = np.asarray(r["boundary_3d"], dtype=float)
                rng = b.max(axis=0) - b.min(axis=0)
                v = int(np.argmin(rng))
                ring = b[:, [i for i in range(3) if i != v]]
            else:
                continue
            if len(ring) >= 3:
                rooms.append((r.get("room_id"), r.get("area_m2"), ring))
    return rooms, np.asarray(wo, dtype=float)


def frac_points_in_rooms(pts2d, rings):
    """Fraction of cloud points that fall inside ANY room polygon."""
    inside = np.zeros(len(pts2d), dtype=bool)
    for _, _, ring in rings:
        inside |= MplPath(ring).contains_points(pts2d)
    return inside.mean(), inside


def main():
    if not os.path.isfile(LAZ_PATH):
        raise SystemExit(f"LAZ not found: {LAZ_PATH}\n"
                         f"Generate it with lcc2las.py, or point LAZ_PATH at it.")
    if not os.path.isfile(ROOMS_JSON):
        raise SystemExit(f"rooms.json not found: {ROOMS_JSON}")

    xyz = load_cloud(LAZ_PATH)
    v, h = detect_axes(xyz)
    print(f"Cloud: {len(xyz):,} pts | vertical axis = {'XYZ'[v]} | "
          f"horizontal = {'XYZ'[h[0]]},{'XYZ'[h[1]]}")
    print(f"Cloud horizontal bbox: "
          f"{'XYZ'[h[0]]} [{xyz[:,h[0]].min():.2f}, {xyz[:,h[0]].max():.2f}]  "
          f"{'XYZ'[h[1]]} [{xyz[:,h[1]].min():.2f}, {xyz[:,h[1]].max():.2f}]")

    cloud2d = xyz[:, h]
    rooms, wo = collect_rings(ROOMS_JSON)
    print(f"Rooms: {len(rooms)} | world_offset = {np.round(wo, 3).tolist()}")
    off_uv = np.array([wo[h[0]], wo[h[1]]])

    # A/B: rooms as written (baked native frame) vs rooms shifted back to the
    # centered frame (subtract the offset). Only the native version should
    # overlay the cloud.
    rings_native   = rooms
    rings_centered = [(rid, a, ring - off_uv) for rid, a, ring in rooms]

    # Quantitative discriminator
    sub = cloud2d
    if len(cloud2d) > 500_000:
        sub = cloud2d[np.random.default_rng(0).choice(len(cloud2d), 500_000, replace=False)]
    f_native, _   = frac_points_in_rooms(sub, rings_native)
    f_centered, _ = frac_points_in_rooms(sub, rings_centered)
    print("\n── Point-in-room coverage (higher = polygons sit on the cloud) ──")
    print(f"  WITH offset (baked native): {f_native*100:5.1f}% of cloud points inside rooms")
    print(f"  WITHOUT offset (centered) : {f_centered*100:5.1f}%")
    verdict = ("PASS — offset aligns rooms to the cloud"
               if f_native > 0.15 and f_native > 3 * max(f_centered, 1e-6)
               else "CHECK — open the PNG; alignment is not clearly better with offset")
    print(f"  VERDICT: {verdict}")

    # Visual A/B
    pts = cloud2d
    if len(pts) > MAX_PLOT_PTS:
        pts = pts[np.random.default_rng(1).choice(len(pts), MAX_PLOT_PTS, replace=False)]
    fig, axes = plt.subplots(1, 2, figsize=(22, 11))
    for ax, (title, rings) in zip(
            axes, [("WITH world_offset (baked) — should ALIGN", rings_native),
                   ("WITHOUT offset (centered) — should be OFF", rings_centered)]):
        ax.scatter(pts[:, 0], pts[:, 1], s=0.4, c="#9aa7b4", alpha=0.35, linewidths=0)
        for rid, area, ring in rings:
            ax.add_patch(MplPolygon(ring, closed=True, fill=True,
                                    facecolor="#2196F3", alpha=0.30,
                                    edgecolor="#0d47a1", linewidth=1.6))
            cx, cy = ring[:, 0].mean(), ring[:, 1].mean()
            ax.text(cx, cy, f"R{rid}\n{area:.1f}m²", ha="center", va="center",
                    fontsize=8, fontweight="bold", color="black",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, ec="none"))
        ax.set_aspect("equal")
        ax.set_xlabel(f"{'XYZ'[h[0]]} (m)")
        ax.set_ylabel(f"{'XYZ'[h[1]]} (m)")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.2)
    fig.suptitle("world_offset validation — rooms.json over the backend's LAZ cloud",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    print(f"\nSaved overlay → {os.path.abspath(OUT_PNG)}")


if __name__ == "__main__":
    main()
