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


def _pca_line_2d(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares 2D line fit via PCA. Returns (anchor, unit_direction)."""
    centroid = points.mean(axis=0)
    diff = points - centroid
    cov = diff.T @ diff
    _, evecs = np.linalg.eigh(cov)
    direction = evecs[:, -1]
    nrm = float(np.linalg.norm(direction))
    if nrm < 1e-12:
        direction = np.array([1.0, 0.0])
    else:
        direction = direction / nrm
    return centroid, direction


def _perp_dist_2d(pt: np.ndarray, anchor: np.ndarray,
                  direction: np.ndarray) -> float:
    """Perpendicular distance from `pt` to the line (anchor, direction)."""
    v = pt - anchor
    along = float(v @ direction)
    foot = anchor + along * direction
    return float(np.linalg.norm(pt - foot))


def _line_regularize_ring(ring_xyz: Ring3D,
                          inlier_band_m: float,
                          angle_tol_deg: float,
                          min_line_length_m: float,
                          snap_deg: float,
                          area_tol: float) -> Ring3D:
    """Global line clustering + axis snap + corner-intersection reconstruction.

    Pipeline:
      1. Per-edge ``(angle_mod_pi, perp_offset)`` characterization. Edges
         that share a physical wall produce the same pair regardless of
         being interrupted by staircase risers or doorway gaps.
      2. Greedy line discovery: pick the (angle, offset) seed whose
         compatible-edge set has the highest total length; if that total
         meets ``min_line_length_m``, accept the seed as a line and remove
         its inlier edges from the pool. Repeat until no more qualifying
         seeds exist.
      3. Re-fit each accepted line via PCA on its inlier edge endpoints.
      4. Dominant-axis detection (length-weighted) → snap each fitted line
         within ``snap_deg`` of the dominant basis onto the basis. Snapping
         preserves the line's anchor (so its offset is not shifted) while
         straightening direction.
      5. Walk the ring; consecutive same-line edges form a run. Boundaries
         between runs:
           - line ↔ line  →  line-line intersection
           - line ↔ curve →  project end point onto the line
           - curve ↔ curve →  keep original endpoint
         Curve-run interior points are emitted verbatim.
      6. Per-ring area-drift guard: revert to input if drift > ``area_tol``.

    Deterministic. The "global" character is what lets us collapse the
    staircase: horizontal wall edges interrupted by 45° risers still share
    one (angle, offset) bin and are recognized as a single wall.
    """
    if len(ring_xyz) < 4 or inlier_band_m <= 0:
        return ring_xyz
    z = ring_xyz[0][2]
    pts = np.array([(p[0], p[1]) for p in ring_xyz], dtype=float)
    n = len(pts)
    if n < 4:
        return ring_xyz

    # ---- 1. Per-edge characterization ----
    edge_starts = pts
    edge_ends = pts[np.arange(1, n + 1) % n]
    edges_vec = edge_ends - edge_starts
    edge_lens = np.linalg.norm(edges_vec, axis=1)
    valid = edge_lens > 1e-9
    if valid.sum() < 4:
        return ring_xyz
    angles = np.arctan2(edges_vec[:, 1], edges_vec[:, 0]) % math.pi
    midpoints = 0.5 * (edge_starts + edge_ends)
    normals = np.column_stack([-np.sin(angles), np.cos(angles)])
    offsets = np.einsum("ij,ij->i", midpoints, normals)

    angle_tol_rad = math.radians(angle_tol_deg)

    # ---- 2. Greedy line discovery (global, deterministic) ----
    assigned = -np.ones(n, dtype=int)
    lines = []
    while True:
        best_score = 0.0
        best_seed = -1
        best_mask = None
        for i in range(n):
            if assigned[i] >= 0 or not valid[i]:
                continue
            ang_diff = np.abs(angles - angles[i])
            ang_diff = np.minimum(ang_diff, math.pi - ang_diff)
            mask = (
                (assigned < 0) & valid &
                (ang_diff < angle_tol_rad) &
                (np.abs(offsets - offsets[i]) < inlier_band_m)
            )
            score = float(edge_lens[mask].sum())
            if score > best_score:
                best_score = score
                best_seed = i
                best_mask = mask
        if best_seed < 0 or best_score < min_line_length_m:
            break
        # PCA refit on the union of inlier edge endpoints.
        line_pts = []
        for j in np.where(best_mask)[0]:
            line_pts.append(edge_starts[j])
            line_pts.append(edge_ends[j])
        anchor, direction = _pca_line_2d(np.asarray(line_pts))
        line_id = len(lines)
        lines.append({
            "anchor": anchor,
            "direction": direction,
            "length": best_score,
        })
        assigned[best_mask] = line_id

    if not lines:
        return ring_xyz

    # ---- 2b. Staircase absorption ----
    # find_contours emits diagonal sub-pixel risers between adjacent
    # cell-aligned wall points. The riser's own angle is ~45°, so the
    # angle/offset filter in step 2 won't assign it to its parent wall.
    # But BOTH endpoints of a riser are within the wall's inlier band.
    # Reassign each unassigned edge to the line whose worst-endpoint
    # distance is smallest, provided both endpoints are within
    # ``absorb_band`` of that line. Iterate to convergence so newly
    # absorbed edges can refine line fits; in practice 2–3 sweeps
    # plateau.
    absorb_band = inlier_band_m * 2.0
    for _ in range(4):
        changed = False
        for i in range(n):
            if assigned[i] >= 0 or not valid[i]:
                continue
            p_a, p_b = edge_starts[i], edge_ends[i]
            best_line = -1
            best_worst = absorb_band
            for line_id, ln in enumerate(lines):
                d_a = _perp_dist_2d(p_a, ln["anchor"], ln["direction"])
                d_b = _perp_dist_2d(p_b, ln["anchor"], ln["direction"])
                worst = max(d_a, d_b)
                if worst < best_worst:
                    best_worst = worst
                    best_line = line_id
            if best_line >= 0:
                assigned[i] = best_line
                changed = True
        if not changed:
            break
        # Refit each line on its (potentially expanded) inlier set.
        for line_id in range(len(lines)):
            mask = assigned == line_id
            if mask.sum() < 1:
                continue
            line_pts = []
            for j in np.where(mask)[0]:
                line_pts.append(edge_starts[j])
                line_pts.append(edge_ends[j])
            anchor, direction = _pca_line_2d(np.asarray(line_pts))
            lines[line_id]["anchor"] = anchor
            lines[line_id]["direction"] = direction
            lines[line_id]["length"] = float(edge_lens[mask].sum())

    # ---- 2c. Merge co-linear-ish lines ----
    # Greedy discovery on a wiggly wall produces several near-parallel lines
    # at slightly different offsets. After absorption these are each backed
    # by real edges, but they represent ONE physical wall. Without merging,
    # consecutive runs along the wall produce wild line-line intersections.
    # Merge any pair where the angle delta < angle_tol and the perpendicular
    # distance between anchors is < merge_band.
    merge_band = inlier_band_m * 1.5
    merged_something = True
    while merged_something:
        merged_something = False
        for i in range(len(lines)):
            if lines[i] is None:
                continue
            for j in range(i + 1, len(lines)):
                if lines[j] is None:
                    continue
                d_i, d_j = lines[i]["direction"], lines[j]["direction"]
                cos_a = min(1.0, abs(float(d_i @ d_j)))
                if math.acos(cos_a) > angle_tol_rad:
                    continue
                d_ij = _perp_dist_2d(lines[i]["anchor"],
                                     lines[j]["anchor"], lines[j]["direction"])
                d_ji = _perp_dist_2d(lines[j]["anchor"],
                                     lines[i]["anchor"], lines[i]["direction"])
                if max(d_ij, d_ji) > merge_band:
                    continue
                mask = (assigned == i) | (assigned == j)
                line_pts = []
                for k in np.where(mask)[0]:
                    line_pts.append(edge_starts[k])
                    line_pts.append(edge_ends[k])
                a, d = _pca_line_2d(np.asarray(line_pts))
                lines[i]["anchor"] = a
                lines[i]["direction"] = d
                lines[i]["length"] = float(edge_lens[mask].sum())
                assigned[assigned == j] = i
                lines[j] = None
                merged_something = True
                break
            if merged_something:
                break
    # Compact line array + remap assigned ids.
    remap = {}
    compact: list = []
    for old, ln in enumerate(lines):
        if ln is None:
            continue
        remap[old] = len(compact)
        compact.append(ln)
    lines = compact
    for k in range(n):
        if assigned[k] >= 0:
            assigned[k] = remap.get(int(assigned[k]), -1)

    if not lines:
        return ring_xyz

    # ---- 3. Dominant axis + snap ----
    if snap_deg > 0:
        bins = np.zeros(90)
        for ln in lines:
            ang = math.degrees(math.atan2(ln["direction"][1],
                                          ln["direction"][0])) % 90.0
            bins[int(ang) % 90] += ln["length"]
        if bins.sum() > 1e-6:
            sm = np.convolve(
                np.concatenate([bins[-2:], bins, bins[:2]]),
                np.ones(5) / 5, mode="valid",
            )
            axis_rad = math.radians(int(np.argmax(sm)))
        else:
            axis_rad = 0.0
        e1 = np.array([math.cos(axis_rad), math.sin(axis_rad)])
        e2 = np.array([-math.sin(axis_rad), math.cos(axis_rad)])
        snap_tol = math.radians(snap_deg)
        for ln in lines:
            d = ln["direction"]
            cos1 = min(1.0, abs(float(d @ e1)))
            cos2 = min(1.0, abs(float(d @ e2)))
            ang1 = math.acos(cos1)
            ang2 = math.acos(cos2)
            if ang1 < snap_tol and ang1 <= ang2:
                sign = 1.0 if float(d @ e1) >= 0 else -1.0
                ln["direction"] = sign * e1
            elif ang2 < snap_tol:
                sign = 1.0 if float(d @ e2) >= 0 else -1.0
                ln["direction"] = sign * e2

    # ---- 4. Walk ring → runs of consecutive same-line edges ----
    # Find a true transition to avoid splitting one physical run.
    start = 0
    for i in range(n):
        if assigned[i] != assigned[(i - 1) % n]:
            start = i
            break
    runs = []
    i = 0
    while i < n:
        cur_id = int(assigned[(start + i) % n])
        run_edges = [(start + i) % n]
        j = i + 1
        while j < n and int(assigned[(start + j) % n]) == cur_id:
            run_edges.append((start + j) % n)
            j += 1
        runs.append({"line_id": cur_id, "edges": run_edges})
        i = j
    if len(runs) < 2:
        return ring_xyz

    # ---- 5. Reconstruct vertices ----
    new_xy: List[Tuple[float, float]] = []
    nr = len(runs)
    for k in range(nr):
        cur = runs[k]
        nxt = runs[(k + 1) % nr]
        end_edge = cur["edges"][-1]
        end_pt = pts[(end_edge + 1) % n]
        cur_line = cur["line_id"] >= 0
        nxt_line = nxt["line_id"] >= 0
        if cur_line and nxt_line and cur["line_id"] != nxt["line_id"]:
            ln1, ln2 = lines[cur["line_id"]], lines[nxt["line_id"]]
            v = _line_intersect(ln1["anchor"], ln1["direction"],
                                ln2["anchor"], ln2["direction"])
            if v is None:
                v = end_pt
        elif cur_line and nxt_line and cur["line_id"] == nxt["line_id"]:
            # Two runs collapsed to the same line — same physical wall split
            # by an unassigned (curve) gap we somehow merged away. Keep the
            # original endpoint to be safe.
            ln = lines[cur["line_id"]]
            v = _project_point_on_line(end_pt, ln["anchor"], ln["direction"])
        elif cur_line:
            ln = lines[cur["line_id"]]
            v = _project_point_on_line(end_pt, ln["anchor"], ln["direction"])
        elif nxt_line:
            ln = lines[nxt["line_id"]]
            v = _project_point_on_line(end_pt, ln["anchor"], ln["direction"])
        else:
            v = end_pt
        new_xy.append((float(v[0]), float(v[1])))
        # Curve interior points (only when nxt is curve and has more than
        # one edge — the start vertex of its first edge is the one we just
        # emitted).
        if not nxt_line and len(nxt["edges"]) > 1:
            for idx in range(1, len(nxt["edges"])):
                ei = nxt["edges"][idx]
                p = pts[ei]
                new_xy.append((float(p[0]), float(p[1])))

    cleaned: List[Tuple[float, float]] = []
    for p in new_xy:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0],
                                     p[1] - cleaned[-1][1]) > 1e-4:
            cleaned.append(p)
    if len(cleaned) >= 2:
        f, l = cleaned[0], cleaned[-1]
        if math.hypot(f[0] - l[0], f[1] - l[1]) <= 1e-4:
            cleaned.pop()
    if len(cleaned) < 3:
        return ring_xyz

    try:
        new_poly = Polygon(cleaned)
        if not new_poly.is_valid:
            new_poly = new_poly.buffer(0)
        if new_poly.is_empty or new_poly.geom_type != "Polygon":
            return ring_xyz
        # Final RDP pass at a small tolerance to collapse near-collinear
        # vertices left behind by reconstruction. Two adjacent runs of the
        # same line_id still produce two vertices via intersection that
        # happen to land collinearly; same for nearly-parallel detected
        # lines that snap to the same axis. ε=2 cm is well below any real
        # corner offset.
        new_poly = new_poly.simplify(0.02, preserve_topology=True)
        if new_poly.is_empty or new_poly.geom_type != "Polygon":
            return ring_xyz
        orig_poly = Polygon([(p[0], p[1]) for p in ring_xyz])
        if not orig_poly.is_valid:
            orig_poly = orig_poly.buffer(0)
        drift = abs(new_poly.area - orig_poly.area) / max(orig_poly.area, 1e-9)
        if drift > area_tol:
            return ring_xyz
        final_xy = list(new_poly.exterior.coords)[:-1]
    except Exception:
        return ring_xyz

    return [[round(x, 3), round(y, 3), z] for x, y in final_xy]


def simplify_room_polygon(outer: Ring3D, holes: List[Ring3D],
                          tolerance_m: float, snap_deg: float,
                          area_tol: float,
                          *,
                          regularize_enabled: bool = False,
                          regularize_inlier_band_m: float = 0.10,
                          regularize_angle_tol_deg: float = 10.0,
                          regularize_min_line_length_m: float = 0.30,
                          regularize_snap_deg: float = 8.0,
                          ) -> Tuple[Ring3D, List[Ring3D]]:
    """RDP → (optional line-regularize OR Manhattan snap) on each ring.

    Two regularization paths share the post-RDP rings:

    * ``regularize_enabled=True`` runs the hybrid line-RANSAC + axis-snap +
      corner-intersection regularizer. Produces blueprint-like polygons with
      ~one vertex per real corner; curved spans keep their point samples.
      The right tool for ``find_contours``-sourced rings where ~50% of edges
      are 45° staircase artifacts.
    * Otherwise the legacy ``_snap_ring`` Manhattan snap runs (no-op on
      staircase input but useful for already-orthogonal polygons).

    If shapely is not installed, returns the input rings unchanged. Each ring
    is processed independently; per-ring fallbacks on drift do not affect
    other rings.
    """
    if not _HAS_SHAPELY or (
        tolerance_m <= 0 and snap_deg <= 0 and not regularize_enabled
    ):
        return outer, holes

    new_outer = _rdp_ring(outer, tolerance_m) if tolerance_m > 0 else outer
    new_holes = [_rdp_ring(h, tolerance_m) if tolerance_m > 0 else h for h in holes]

    if regularize_enabled:
        new_outer = _line_regularize_ring(
            new_outer,
            inlier_band_m=regularize_inlier_band_m,
            angle_tol_deg=regularize_angle_tol_deg,
            min_line_length_m=regularize_min_line_length_m,
            snap_deg=regularize_snap_deg,
            area_tol=area_tol,
        )
        new_holes = [
            _line_regularize_ring(
                h,
                inlier_band_m=regularize_inlier_band_m,
                angle_tol_deg=regularize_angle_tol_deg,
                min_line_length_m=regularize_min_line_length_m,
                snap_deg=regularize_snap_deg,
                area_tol=area_tol,
            )
            for h in new_holes
        ]
    elif snap_deg > 0:
        rings_xy = [[(p[0], p[1]) for p in new_outer]] + \
                   [[(p[0], p[1]) for p in h] for h in new_holes]
        axis = _dominant_axis_angle(rings_xy)
        new_outer = _snap_ring(new_outer, axis, snap_deg, area_tol)
        new_holes = [_snap_ring(h, axis, snap_deg, area_tol) for h in new_holes]

    return new_outer, new_holes


def ring_to_2d(ring_xyz: Ring3D) -> List[List[float]]:
    """Drop the z column from a ring."""
    return [[p[0], p[1]] for p in ring_xyz]
