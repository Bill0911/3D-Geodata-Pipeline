"""
identify_counter_cluster.py
============================
Diagnostic for the "kitchen counter classified as wall" problem.

Given a run folder and (optionally) a XYZ point clicked in CloudCompare on the
kitchen counter, this script:

  1. Loads `_walls_cleaned.ply` and runs DBSCAN itself to recover per-wall
     cluster identity (the saved `_cluster_labels.npy` labels REST, not walls,
     so we can't use it).
  2. Identifies the cluster containing the clicked point (or scans all
     clusters if no point is given).
  3. For each cluster of interest, reports:
       - cluster id, point count
       - bbox (min/max in vertical axis = floor-relative height)
       - layer-presence pattern (the same 10-bin Fotsing test the filter uses)
       - "hollow-cluster" diagnosis: high presence at top AND bottom, gap in
         middle (= counter+wall composite — defeats column-completeness)
       - distance from the cluster's plane to the next parallel plane (proxy
         for "is there a real wall behind this candidate cabinet?")
  4. Writes a coloured `_counter_diagnosis.ply` where the suspect cluster is
     red, the other walls are blue.

USAGE
-----
    # interactive XYZ from CloudCompare
    python identify_counter_cluster.py <run_folder> --click 4.776813 -3.386876 -1.031240

    # scan everything, no click
    python identify_counter_cluster.py <run_folder>

The script auto-detects the base_name by globbing `*_walls_cleaned.ply`.
Vertical axis is auto-detected as the one with the smallest range (matches
the pipeline convention).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import open3d as o3d


class _Tee:
    """File-and-stdout tee so the script's output also lands in the run folder."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self._streams:
            st.flush()


# ── helpers ────────────────────────────────────────────────────────────────
def _detect_vertical_axis(pts: np.ndarray) -> int:
    """Smallest-range axis = vertical (matches pipeline convention)."""
    return int(np.argmin(pts.max(axis=0) - pts.min(axis=0)))


def _layer_presence(heights: np.ndarray,
                    h_min: float, h_max: float,
                    n_layers: int = 10,
                    min_pts_per_layer: int = 3) -> tuple[list[bool], np.ndarray]:
    """Replicates `filter_furniture_by_layer_stacking` pattern."""
    edges = np.linspace(h_min, h_max, n_layers + 1)
    counts = np.zeros(n_layers, dtype=int)
    # top edge inclusive
    bins = np.clip(np.searchsorted(edges, heights, side="right") - 1,
                   0, n_layers - 1)
    for b in bins:
        counts[b] += 1
    occupied = [c >= min_pts_per_layer for c in counts]
    return occupied, counts


def _diagnose_hollow(occupied: list[bool]) -> str:
    """Detect cabinet+wall composite pattern:
       presence at bottom AND top, gap in middle."""
    n = len(occupied)
    if not any(occupied):
        return "empty"
    first = next(i for i, x in enumerate(occupied) if x)
    last = next(i for i, x in enumerate(reversed(occupied)) if x)
    last = n - 1 - last
    n_present = sum(occupied)
    n_missing_inside = sum(1 for i in range(first, last + 1) if not occupied[i])
    if first <= 1 and last >= n - 2 and n_missing_inside >= 2:
        return f"HOLLOW (missing {n_missing_inside} interior layers; counter+wall composite)"
    if first <= 1 and last < n - 2:
        return f"BOTTOM-ANCHORED (missing top {n - 1 - last} layers; cabinet pattern)"
    if first > 1 and last >= n - 2:
        return f"TOP-ANCHORED (missing bottom {first} layers; ceiling fixture)"
    return f"CONTIGUOUS (presence {n_present}/{n})"


def _plane_from_points(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Best-fit plane via PCA. Returns (normal, d) for n·x + d = 0."""
    centroid = pts.mean(axis=0)
    cov = np.cov((pts - centroid).T)
    _, _, vh = np.linalg.svd(cov)
    normal = vh[-1]
    d = -float(normal @ centroid)
    return normal, d


# ── main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_folder")
    ap.add_argument("--click", nargs=3, type=float, metavar=("X", "Y", "Z"),
                    default=None,
                    help="XYZ from CloudCompare; finds the cluster nearest "
                         "to this point and focuses on it.")
    ap.add_argument("--top-suspects", type=int, default=10,
                    help="When no --click, list this many most-suspect clusters")
    ap.add_argument("--inlier-band-mult", type=float, default=2.0,
                    help="Multiplier on RANSAC threshold to decide which "
                         "points belong to which plane (default 2.0 = ±2× "
                         "threshold). Larger = more permissive.")
    args = ap.parse_args()

    run_folder = args.run_folder
    if not os.path.isdir(run_folder):
        sys.exit(f"Not a directory: {run_folder}")

    # Layout-aware artifact discovery: new layout splits RANSAC outputs
    # under stages/ransac/ and clustering outputs under stages/clustering/;
    # legacy keeps everything flat. Search both.
    _here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    from pipeline_paths import stage_dir, logs_dir
    cluster_dir = stage_dir(run_folder, "clustering", create=False)
    ransac_dir = stage_dir(run_folder, "ransac", create=False)

    walls_glob = (glob.glob(os.path.join(cluster_dir, "*_walls_cleaned.ply"))
                  or glob.glob(os.path.join(run_folder, "*_walls_cleaned.ply")))
    if not walls_glob:
        sys.exit(f"No _walls_cleaned.ply found in {run_folder}")
    walls_path = walls_glob[0]
    base_name = os.path.basename(walls_path).replace("_walls_cleaned.ply", "")

    floor_path = os.path.join(ransac_dir, f"{base_name}_floor.ply")
    if not os.path.exists(floor_path):
        floor_path = os.path.join(run_folder, f"{base_name}_floor.ply")
    ceil_path = os.path.join(ransac_dir, f"{base_name}_ceiling.ply")
    if not os.path.exists(ceil_path):
        ceil_path = os.path.join(run_folder, f"{base_name}_ceiling.ply")

    # tee stdout into a log file alongside the other stage logs
    log_path = os.path.join(logs_dir(run_folder), "counter_diagnosis.log")
    log_fp = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_fp)

    print(f"  walls : {walls_path}")
    print(f"  base  : {base_name}")
    print(f"  log   : {log_path}")

    walls_pcd = o3d.io.read_point_cloud(walls_path)
    pts = np.asarray(walls_pcd.points)
    if len(pts) == 0:
        sys.exit("Empty walls cloud.")

    # ── group wall points by plane equation, NOT by DBSCAN ─────────
    # DBSCAN bridges across corners (every wall touches another wall and
    # the corner points are < eps apart) so it produces one giant cluster.
    # Plane-equation grouping gives us one group per RANSAC-detected wall;
    # co-planar surfaces (counter front + wall above) end up in the same
    # group, which is exactly what we want — that's the merged-composite
    # case our diagnosis is targeting.
    plane_path = os.path.join(ransac_dir, f"{base_name}_plane_models.npy")
    if not os.path.exists(plane_path):
        plane_path = os.path.join(run_folder, f"{base_name}_plane_models.npy")
    plane_data = np.load(plane_path, allow_pickle=True).item()
    wall_planes = plane_data["wall_planes"]   # list of (eq, n_points)
    threshold = float(plane_data["threshold"])
    inlier_band = max(threshold * args.inlier_band_mult, 0.05)
    print(f"  plane equations: {len(wall_planes)} walls in _plane_models.npy")
    print(f"  RANSAC threshold: {threshold:.4f}, "
          f"using inlier band ±{inlier_band:.4f}m for grouping")

    plane_eqs = np.array([w[0] for w in wall_planes])  # (W, 4) [a,b,c,d]
    if plane_eqs.size == 0:
        sys.exit("No wall planes in _plane_models.npy — nothing to diagnose.")

    # signed distance from every point to every plane: (N, W)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])   # homogeneous
    dist = np.abs(pts_h @ plane_eqs.T)                 # (N, W)
    nearest = np.argmin(dist, axis=1)
    nearest_dist = dist[np.arange(len(pts)), nearest]
    # Points further than the inlier band from any plane → label -1
    labels = np.where(nearest_dist <= inlier_band, nearest, -1)
    n_groups = len(wall_planes)
    n_noise = int((labels < 0).sum())
    n_assigned = int((labels >= 0).sum())
    print(f"  → {n_groups} plane-groups, {n_assigned:,} pts assigned, "
          f"{n_noise:,} pts beyond inlier band")

    # vertical axis + room bounds (need floor + ceiling for layer bins)
    floor = np.asarray(o3d.io.read_point_cloud(floor_path).points)
    ceil = np.asarray(o3d.io.read_point_cloud(ceil_path).points)
    v_axis = _detect_vertical_axis(np.vstack([pts, floor, ceil]))
    h_floor = float(floor[:, v_axis].mean())
    h_ceil = float(ceil[:, v_axis].mean())
    h_range = h_ceil - h_floor
    print(f"  vertical axis = {'XYZ'[v_axis]}, "
          f"floor={h_floor:.3f}, ceiling={h_ceil:.3f}, height={h_range:.3f}m")

    unique_clusters = sorted(set(int(l) for l in labels) - {-1})
    print(f"  clusters: {len(unique_clusters)} (excluding noise)")

    # ── per-cluster stats ────────────────────────────────────────────
    rows = []
    for cid in unique_clusters:
        mask = (labels == cid)
        cpts = pts[mask]
        n = len(cpts)
        h = cpts[:, v_axis]
        h_lo, h_hi = float(h.min()), float(h.max())
        occupied, counts = _layer_presence(h, h_floor, h_ceil)
        diag = _diagnose_hollow(occupied)
        normal, d = _plane_from_points(cpts)
        # horizontal width: span of point projection onto a horizontal axis
        # perpendicular to the plane normal
        n_h = normal.copy()
        n_h[v_axis] = 0.0
        if np.linalg.norm(n_h) > 1e-6:
            n_h /= np.linalg.norm(n_h)
        # tangent in horizontal plane:
        t = np.zeros(3)
        t[(v_axis + 1) % 3] = -n_h[(v_axis + 2) % 3]
        t[(v_axis + 2) % 3] = n_h[(v_axis + 1) % 3]
        if np.linalg.norm(t) > 1e-6:
            t /= np.linalg.norm(t)
        width = float(np.ptp(cpts @ t))
        rows.append({
            "cid": cid,
            "n": n,
            "h_lo_floor_rel": h_lo - h_floor,
            "h_hi_floor_rel": h_hi - h_floor,
            "span": h_hi - h_lo,
            "presence": sum(occupied),
            "pattern": "".join("#" if o else "." for o in occupied),
            "diag": diag,
            "normal": normal,
            "d": d,
            "width": width,
            "centroid": cpts.mean(axis=0),
        })

    # ── flag suspects ────────────────────────────────────────────────
    suspects = []
    for r in rows:
        score = 0
        why = []
        if "HOLLOW" in r["diag"]:
            score += 3; why.append("hollow")
        if "BOTTOM-ANCHORED" in r["diag"]:
            score += 2; why.append("bottom-anchored")
        if r["h_hi_floor_rel"] < 1.8:
            score += 2; why.append("top<1.8m")
        if r["h_lo_floor_rel"] > 0.3:
            score += 1; why.append("floats")
        if r["n"] < 200:
            score += 1; why.append("small")
        # parallel-back-wall test
        for o in rows:
            if o["cid"] == r["cid"]:
                continue
            cos_a = abs(float(r["normal"] @ o["normal"]))
            if cos_a < 0.95:
                continue
            # signed distance from r's centroid to o's plane
            dist = abs(float(o["normal"] @ r["centroid"] + o["d"]))
            if 0.3 < dist < 0.8 and o["h_hi_floor_rel"] > r["h_hi_floor_rel"] + 0.5:
                score += 2
                why.append(f"parallel-taller-wall@{dist:.2f}m(cid{o['cid']})")
                break
        r["score"] = score
        r["why"] = why
        if score >= 2:
            suspects.append(r)

    # ── click resolution ─────────────────────────────────────────────
    focus_cid = None
    if args.click:
        click = np.array(args.click, dtype=float)
        d2 = np.sum((pts - click) ** 2, axis=1)
        nearest = int(np.argmin(d2))
        focus_cid = int(labels[nearest])
        print(f"\n  CLICKED {click.tolist()} → nearest pt #{nearest} "
              f"({np.sqrt(d2[nearest]):.3f}m), cluster id = {focus_cid}")

    # ── reporting ────────────────────────────────────────────────────
    def _print(r):
        why = " | " + ", ".join(r["why"]) if r["why"] else ""
        print(f"  cid={r['cid']:>3}  n={r['n']:>5}  "
              f"h=[{r['h_lo_floor_rel']:+.2f},{r['h_hi_floor_rel']:+.2f}]  "
              f"span={r['span']:.2f}  width={r['width']:.2f}  "
              f"pat={r['pattern']} ({r['presence']}/10)  "
              f"score={r.get('score',0)}  {r['diag']}{why}")

    if focus_cid is not None:
        print("\n=== FOCUSED CLUSTER (clicked) ===")
        for r in rows:
            if r["cid"] == focus_cid:
                _print(r)
                break

    print(f"\n=== TOP {min(args.top_suspects, len(suspects))} SUSPECT CLUSTERS ===")
    for r in sorted(suspects, key=lambda x: -x["score"])[:args.top_suspects]:
        _print(r)

    print(f"\n=== ALL CLUSTERS (sorted by point count) ===")
    for r in sorted(rows, key=lambda x: -x["n"]):
        _print(r)

    # ── colour-tagged output ─────────────────────────────────────────
    out = o3d.geometry.PointCloud()
    out.points = walls_pcd.points
    colors = np.full((len(pts), 3), [0.3, 0.4, 0.9])  # blue
    suspect_ids = {r["cid"] for r in suspects}
    if focus_cid is not None:
        suspect_ids.add(focus_cid)
    for cid in suspect_ids:
        colors[labels == cid] = [0.95, 0.2, 0.2]  # red
    if focus_cid is not None:
        colors[labels == focus_cid] = [1.0, 0.9, 0.0]  # yellow for focus
    out.colors = o3d.utility.Vector3dVector(colors)
    out_path = os.path.join(run_folder, f"{base_name}_counter_diagnosis.ply")
    o3d.io.write_point_cloud(out_path, out)
    print(f"\n  saved: {out_path}")
    print("    yellow = clicked cluster, red = suspect, blue = other walls")


if __name__ == "__main__":
    main()
