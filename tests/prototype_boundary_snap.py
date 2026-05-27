"""Prototype #2: RDP + Manhattan orthogonal snap with data-driven dominant axis.

Pipeline per ring:
  1. shapely.simplify(tolerance, preserve_topology=True)
  2. detect dominant orientation from length-weighted edge-angle histogram
     (mod 90 deg — both a wall and its perpendicular vote for the same axis)
  3. for each edge whose angle is within snap_deg of the dominant basis OR its
     perpendicular, snap that edge to be exactly axis-aligned
  4. recover vertices as pairwise intersections of consecutive snapped edges
     (non-snapped edges keep their original endpoints)
  5. validate area drift; fall back to RDP-only ring if drift exceeds threshold

Renders 3-column PNG: Original | RDP only | RDP + Snap.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPoly
from shapely.geometry import Polygon

IN = Path("/mnt/c/Users/dober/Desktop/emit-it_appartement-variations_2025-12-08_1542/office/result/office_bill_clearer_version_rooms.json")
OUT = IN.with_name("boundary_simplify_3way_comparison.png")

TOL = 0.05          # RDP tolerance (m)
SNAP_DEG = 8.0      # edges within ±SNAP_DEG of dominant basis get snapped
AREA_TOL = 0.02     # reject snap if area drifts > 2%


# ---------- RDP ----------
def rdp_ring(ring_xyz, tol):
    if len(ring_xyz) < 4:
        return ring_xyz
    z = ring_xyz[0][2]
    xy = [(p[0], p[1]) for p in ring_xyz]
    poly = Polygon(xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.is_empty or poly.geom_type != "Polygon":
            return ring_xyz
    simp = poly.simplify(tol, preserve_topology=True)
    if simp.is_empty or simp.geom_type != "Polygon":
        return ring_xyz
    return [[x, y, z] for x, y in list(simp.exterior.coords)[:-1]]


# ---------- dominant orientation ----------
def dominant_axis_angle(rings_xy):
    """Return dominant axis angle in radians in [0, pi/2).
    Length-weighted histogram of edge angles mod 90 deg."""
    bins = np.zeros(90)  # 1-deg bins over [0, 90)
    for ring in rings_xy:
        n = len(ring)
        for i in range(n):
            x0, y0 = ring[i]
            x1, y1 = ring[(i + 1) % n]
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy)
            if L < 1e-6:
                continue
            ang = math.degrees(math.atan2(dy, dx)) % 90.0
            b = int(ang) % 90
            bins[b] += L
    if bins.sum() < 1e-6:
        return 0.0
    # smooth (circular) so adjacent bins reinforce
    sm = np.convolve(np.concatenate([bins[-2:], bins, bins[:2]]), np.ones(5) / 5, mode="valid")
    return math.radians(int(np.argmax(sm)))


# ---------- snap ----------
def snap_ring(ring_xyz, axis_angle_rad, snap_deg, area_tol):
    """Snap near-orthogonal runs to dominant basis, merge runs into single edges,
    re-intersect at corners. Falls back to input ring if drift exceeds area_tol."""
    if len(ring_xyz) < 4:
        return ring_xyz
    z = ring_xyz[0][2]
    pts = np.array([(p[0], p[1]) for p in ring_xyz], dtype=float)
    n = len(pts)

    e1 = np.array([math.cos(axis_angle_rad), math.sin(axis_angle_rad)])
    e2 = np.array([-math.sin(axis_angle_rad), math.cos(axis_angle_rad)])
    snap_tol_rad = math.radians(snap_deg)

    # Per-edge classification: snap class in {('e1', +1), ('e1', -1), ('e2', +1), ('e2', -1), None}
    edge_class = []
    edge_len = []
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        edge_len.append(L)
        if L < 1e-9:
            edge_class.append(None)
            continue
        u = d / L
        dot1 = float(np.dot(u, e1))
        dot2 = float(np.dot(u, e2))
        ang1 = math.acos(min(1.0, abs(dot1)))
        ang2 = math.acos(min(1.0, abs(dot2)))
        if ang1 < snap_tol_rad and ang1 <= ang2:
            edge_class.append(("e1", 1 if dot1 >= 0 else -1))
        elif ang2 < snap_tol_rad:
            edge_class.append(("e2", 1 if dot2 >= 0 else -1))
        else:
            edge_class.append(None)

    if all(c is None for c in edge_class):
        return ring_xyz

    # Group consecutive edges with identical class into runs.
    # Walk the ring; rotate so we start at a run boundary (transition point).
    start = 0
    for i in range(n):
        if edge_class[i] != edge_class[(i - 1) % n]:
            start = i
            break

    runs = []  # list of dicts: {class, edge_indices, vertex_indices_inclusive}
    i = 0
    while i < n:
        idx = (start + i) % n
        cls = edge_class[idx]
        run_edges = [idx]
        j = i + 1
        while j < n:
            nxt = (start + j) % n
            if edge_class[nxt] == cls:
                run_edges.append(nxt)
                j += 1
            else:
                break
        # vertices spanned: from edge[idx].start to edge[run_edges[-1]].end
        v_start = run_edges[0]
        v_end = (run_edges[-1] + 1) % n
        runs.append({"class": cls, "edges": run_edges, "v_start": v_start, "v_end": v_end})
        i = j

    # For each snapped run, compute representative line = length-weighted average
    # perpendicular offset along the snap direction.
    # Line is parameterized as (anchor_pt, direction).
    def repr_line(run):
        cls = run["class"]
        direction = (cls[1] * (e1 if cls[0] == "e1" else e2))
        # Use length-weighted centroid of the run's vertices as anchor;
        # then project onto a perpendicular axis to find the "offset" line.
        verts = []
        weights = []
        for ei in run["edges"]:
            p0, p1 = pts[ei], pts[(ei + 1) % n]
            L = edge_len[ei]
            verts.append(0.5 * (p0 + p1))
            weights.append(max(L, 1e-9))
        verts = np.array(verts)
        weights = np.array(weights)
        anchor = (verts * weights[:, None]).sum(axis=0) / weights.sum()
        return anchor, direction

    # Build new vertices: at each run boundary, intersect repr lines of the two adjacent runs.
    # For unsnapped runs, keep original vertices verbatim.
    new_pts = []
    n_runs = len(runs)
    for r in range(n_runs):
        run = runs[r]
        next_run = runs[(r + 1) % n_runs]
        if run["class"] is not None and next_run["class"] is not None:
            a1, d1 = repr_line(run)
            a2, d2 = repr_line(next_run)
            v = line_intersect(a1, d1, a2, d2)
            if v is None:
                v = pts[run["v_end"]]  # parallel -> keep original boundary vertex
            # For a snapped run, the run start vertex was already produced by the
            # previous boundary (or by the start of the polygon). Emit only end vertex.
            new_pts.append((float(v[0]), float(v[1])))
        elif run["class"] is not None and next_run["class"] is None:
            # Project the boundary vertex onto this run's line; emit it.
            a1, d1 = repr_line(run)
            v = project_point_on_line(pts[run["v_end"]], a1, d1)
            new_pts.append((float(v[0]), float(v[1])))
        else:
            # Unsnapped run: emit all its interior vertices and its end vertex verbatim.
            # Interior = v_start+1 .. v_end-1, plus v_end.
            cur = run["v_start"]
            steps = len(run["edges"])
            for k in range(1, steps + 1):
                vi = (cur + k) % n
                new_pts.append((float(pts[vi][0]), float(pts[vi][1])))

    # Dedupe consecutive
    cleaned = []
    for p in new_pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-4:
            cleaned.append(p)
    if len(cleaned) < 3:
        return ring_xyz

    try:
        new_poly = Polygon(cleaned)
        if not new_poly.is_valid:
            new_poly = new_poly.buffer(0)
        if new_poly.is_empty or new_poly.geom_type != "Polygon":
            return ring_xyz
        orig_poly = Polygon([(p[0], p[1]) for p in ring_xyz])
        drift = abs(new_poly.area - orig_poly.area) / max(orig_poly.area, 1e-9)
        if drift > area_tol:
            return ring_xyz
        final_xy = list(new_poly.exterior.coords)[:-1]
    except Exception:
        return ring_xyz

    return [[round(x, 3), round(y, 3), z] for x, y in final_xy]


def line_intersect(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-9:
        return None
    diff = p2 - p1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    return p1 + t * d1


def project_point_on_line(pt, line_pt, line_dir):
    v = pt - line_pt
    t = float(np.dot(v, line_dir))
    return line_pt + t * line_dir


# ---------- per-room pipeline ----------
def process_room(room, mode):
    """mode: 'orig' | 'rdp' | 'snap'."""
    outer = room["boundary_3d"]
    holes = room.get("holes_3d", [])
    if mode == "orig":
        return outer, holes

    rdp_outer = rdp_ring(outer, TOL)
    rdp_holes = [rdp_ring(h, TOL) for h in holes]
    if mode == "rdp":
        return rdp_outer, rdp_holes

    # snap: detect dominant axis from RDP outer + holes
    rings_xy = [[(p[0], p[1]) for p in rdp_outer]] + [[(p[0], p[1]) for p in h] for h in rdp_holes]
    axis = dominant_axis_angle(rings_xy)
    snap_outer = snap_ring(rdp_outer, axis, SNAP_DEG, AREA_TOL)
    snap_holes = [snap_ring(h, axis, SNAP_DEG, AREA_TOL) for h in rdp_holes]
    return snap_outer, snap_holes


# ---------- rendering ----------
def draw_room(ax, outer, holes, room_meta, color, vertex_count):
    xy = [(p[0], p[1]) for p in outer]
    ax.add_patch(MplPoly(xy, closed=True, facecolor=color, edgecolor="black",
                          linewidth=0.9, alpha=0.35))
    xs, ys = zip(*xy)
    ax.plot(xs, ys, "o", color="black", markersize=2.2)
    for h in holes:
        if len(h) < 3:
            continue
        hxy = [(p[0], p[1]) for p in h]
        ax.add_patch(MplPoly(hxy, closed=True, facecolor="white", edgecolor="red", linewidth=0.7))
        hxs, hys = zip(*hxy)
        ax.plot(hxs, hys, "o", color="red", markersize=1.5)
    cx, cy = room_meta["centroid"]
    ax.text(cx, cy, f"R{room_meta['room_id']}\n{room_meta['area_m2']:.1f}m²\n{vertex_count}v",
            ha="center", va="center", fontsize=7, weight="bold")


def main():
    data = json.loads(IN.read_text())
    storeys = data["storeys"]
    n_s = len(storeys)
    cols = ["orig", "rdp", "snap"]
    col_titles = ["Original", f"RDP only (ε={TOL}m)", f"RDP + Manhattan snap (±{SNAP_DEG:.0f}°)"]
    colors = ["#4C9", "#9C4", "#49C", "#C94", "#94C", "#C49"]

    fig, axes = plt.subplots(n_s, 3, figsize=(20, 6 * n_s))
    if n_s == 1:
        axes = [axes]

    for si, storey in enumerate(storeys):
        for ci, mode in enumerate(cols):
            ax = axes[si][ci]
            total_v = 0
            total_area_orig = 0.0
            total_area_now = 0.0
            for ri, room in enumerate(storey["rooms"]):
                outer, holes = process_room(room, mode)
                vc = len(outer) + sum(len(h) for h in holes)
                total_v += vc
                draw_room(ax, outer, holes, room, colors[ri % len(colors)], vc)
                # area accounting
                try:
                    a_orig = Polygon([(p[0], p[1]) for p in room["boundary_3d"]]).area
                    a_now = Polygon([(p[0], p[1]) for p in outer]).area
                    for h in room.get("holes_3d", []):
                        a_orig -= Polygon([(p[0], p[1]) for p in h]).area
                    for h in holes:
                        if len(h) >= 3:
                            a_now -= Polygon([(p[0], p[1]) for p in h]).area
                    total_area_orig += a_orig
                    total_area_now += a_now
                except Exception:
                    pass
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            drift = 100 * abs(total_area_now - total_area_orig) / max(total_area_orig, 1e-9)
            ax.set_title(f"Storey {storey.get('storey_index')} — {col_titles[ci]}\n"
                         f"{total_v} verts, area drift {drift:.2f}%", fontsize=10)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")

    fig.suptitle(f"Room boundary: Original vs RDP vs RDP+Snap — {IN.name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"wrote: {OUT}")

    # Numeric summary
    print(f"\nPer-room vertex counts and area drift:")
    print(f"{'st':>3} {'rm':>3} {'area':>7} {'orig':>6} {'rdp':>6} {'snap':>6} | {'rdp_red%':>8} {'snap_red%':>9} | {'rdp_drift%':>10} {'snap_drift%':>11}")
    grand = {"orig": 0, "rdp": 0, "snap": 0}
    for storey in data["storeys"]:
        for room in storey["rooms"]:
            counts = {}
            drifts = {}
            for mode in ["orig", "rdp", "snap"]:
                outer, holes = process_room(room, mode)
                counts[mode] = len(outer) + sum(len(h) for h in holes)
                if mode == "orig":
                    drifts[mode] = 0.0
                else:
                    a_orig = Polygon([(p[0], p[1]) for p in room["boundary_3d"]]).area
                    a_now = Polygon([(p[0], p[1]) for p in outer]).area
                    drifts[mode] = 100 * abs(a_now - a_orig) / max(a_orig, 1e-9)
            for k in grand:
                grand[k] += counts[k]
            print(f"{storey['storey_index']:>3} {room['room_id']:>3} {room['area_m2']:>7.2f} "
                  f"{counts['orig']:>6} {counts['rdp']:>6} {counts['snap']:>6} | "
                  f"{100*(1-counts['rdp']/counts['orig']):>7.1f}% {100*(1-counts['snap']/counts['orig']):>8.1f}% | "
                  f"{drifts['rdp']:>9.3f}% {drifts['snap']:>10.3f}%")
    print(f"\nTOTAL verts: orig={grand['orig']}  rdp={grand['rdp']}  snap={grand['snap']}")
    print(f"  RDP  reduction: {100*(1-grand['rdp']/grand['orig']):.1f}%")
    print(f"  SNAP reduction: {100*(1-grand['snap']/grand['orig']):.1f}%")


if __name__ == "__main__":
    main()
