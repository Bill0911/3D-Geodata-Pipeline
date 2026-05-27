"""Polygon simplification for room boundaries emitted by region_growing.

Two independent stages, each configurable from ``SegmentationConfig``:

* **RDP** — Ramer-Douglas-Peucker via ``shapely.simplify`` on outer and hole
  rings. Removes vertices that lie within ``tolerance_m`` perpendicular
  distance of the chord between their neighbors. Corners survive.

* **Manhattan snap** — detects the polygon's dominant axis from a length-
  weighted edge-angle histogram (mod 90 deg) and snaps edges within
  ``snap_deg`` of that basis (or its perpendicular) to be axis-aligned.
  Consecutive edges sharing a snap class are merged into a single
  representative line (length-weighted offset), and vertices are recovered
  by pairwise line intersection. Works on arbitrarily rotated scans.

Both stages validate per-ring area drift against the input; any ring that
exceeds ``area_tol`` falls back to its un-modified input so noisy non-
Manhattan rooms never silently corrupt.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

try:
    from shapely.geometry import Polygon
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False


Ring3D = List[List[float]]  # list of [x, y, z]


def _rdp_ring(ring_xyz: Ring3D, tol: float) -> Ring3D:
    if len(ring_xyz) < 4 or tol <= 0:
        return ring_xyz
    z = ring_xyz[0][2]
    poly = Polygon([(p[0], p[1]) for p in ring_xyz])
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.is_empty or poly.geom_type != "Polygon":
            return ring_xyz
    simp = poly.simplify(tol, preserve_topology=True)
    if simp.is_empty or simp.geom_type != "Polygon":
        return ring_xyz
    return [[round(x, 3), round(y, 3), z] for x, y in list(simp.exterior.coords)[:-1]]


def _dominant_axis_angle(rings_xy: List[List[Tuple[float, float]]]) -> float:
    """Length-weighted dominant edge angle in [0, pi/2). 0 rad = world X."""
    bins = np.zeros(90)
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
            bins[int(ang) % 90] += L
    if bins.sum() < 1e-6:
        return 0.0
    sm = np.convolve(
        np.concatenate([bins[-2:], bins, bins[:2]]),
        np.ones(5) / 5, mode="valid",
    )
    return math.radians(int(np.argmax(sm)))


def _line_intersect(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-9:
        return None
    diff = p2 - p1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    return p1 + t * d1


def _project_point_on_line(pt, line_pt, line_dir):
    v = pt - line_pt
    t = float(np.dot(v, line_dir))
    return line_pt + t * line_dir


def _snap_ring(ring_xyz: Ring3D, axis_angle_rad: float,
               snap_deg: float, area_tol: float) -> Ring3D:
    """Snap near-orthogonal edge runs to dominant basis; re-intersect corners.

    Falls back to input ring if result is invalid or area drift exceeds
    ``area_tol``.
    """
    if len(ring_xyz) < 4 or snap_deg <= 0:
        return ring_xyz
    z = ring_xyz[0][2]
    pts = np.array([(p[0], p[1]) for p in ring_xyz], dtype=float)
    n = len(pts)

    e1 = np.array([math.cos(axis_angle_rad), math.sin(axis_angle_rad)])
    e2 = np.array([-math.sin(axis_angle_rad), math.cos(axis_angle_rad)])
    snap_tol_rad = math.radians(snap_deg)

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

    # Rotate ring so we begin at a class boundary, then group into runs.
    start = 0
    for i in range(n):
        if edge_class[i] != edge_class[(i - 1) % n]:
            start = i
            break

    runs = []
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
        runs.append({
            "class": cls,
            "edges": run_edges,
            "v_start": run_edges[0],
            "v_end": (run_edges[-1] + 1) % n,
        })
        i = j

    def repr_line(run):
        cls = run["class"]
        direction = cls[1] * (e1 if cls[0] == "e1" else e2)
        verts, weights = [], []
        for ei in run["edges"]:
            p0, p1 = pts[ei], pts[(ei + 1) % n]
            L = max(edge_len[ei], 1e-9)
            verts.append(0.5 * (p0 + p1))
            weights.append(L)
        verts = np.array(verts)
        weights = np.array(weights)
        anchor = (verts * weights[:, None]).sum(axis=0) / weights.sum()
        return anchor, direction

    new_pts = []
    n_runs = len(runs)
    for r in range(n_runs):
        run = runs[r]
        next_run = runs[(r + 1) % n_runs]
        if run["class"] is not None and next_run["class"] is not None:
            a1, d1 = repr_line(run)
            a2, d2 = repr_line(next_run)
            v = _line_intersect(a1, d1, a2, d2)
            if v is None:
                v = pts[run["v_end"]]
            new_pts.append((float(v[0]), float(v[1])))
        elif run["class"] is not None and next_run["class"] is None:
            a1, d1 = repr_line(run)
            v = _project_point_on_line(pts[run["v_end"]], a1, d1)
            new_pts.append((float(v[0]), float(v[1])))
        else:
            cur = run["v_start"]
            steps = len(run["edges"])
            for k in range(1, steps + 1):
                vi = (cur + k) % n
                new_pts.append((float(pts[vi][0]), float(pts[vi][1])))

    cleaned = []
    for p in new_pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0],
                                     p[1] - cleaned[-1][1]) > 1e-4:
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


def simplify_room_polygon(outer: Ring3D, holes: List[Ring3D],
                          tolerance_m: float, snap_deg: float,
                          area_tol: float) -> Tuple[Ring3D, List[Ring3D]]:
    """Apply RDP then optional Manhattan snap to a room's outer + hole rings.

    If shapely is not installed, returns the input rings unchanged. Each ring
    is processed independently; per-ring fallbacks on drift do not affect
    other rings.
    """
    if not _HAS_SHAPELY or (tolerance_m <= 0 and snap_deg <= 0):
        return outer, holes

    new_outer = _rdp_ring(outer, tolerance_m) if tolerance_m > 0 else outer
    new_holes = [_rdp_ring(h, tolerance_m) if tolerance_m > 0 else h for h in holes]

    if snap_deg > 0:
        rings_xy = [[(p[0], p[1]) for p in new_outer]] + \
                   [[(p[0], p[1]) for p in h] for h in new_holes]
        axis = _dominant_axis_angle(rings_xy)
        new_outer = _snap_ring(new_outer, axis, snap_deg, area_tol)
        new_holes = [_snap_ring(h, axis, snap_deg, area_tol) for h in new_holes]

    return new_outer, new_holes


def ring_to_2d(ring_xyz: Ring3D) -> List[List[float]]:
    """Drop the z column from a ring."""
    return [[p[0], p[1]] for p in ring_xyz]
