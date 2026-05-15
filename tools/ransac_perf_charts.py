"""
ransac_perf_charts.py — produces the 8-chart RANSAC performance dashboard
proposed by the pipeline-performance-visualizer audit.

Usage (Windows shell):
    python tools/ransac_perf_charts.py ^
        --scan name=apartment   path="C:/Users/.../app_unfiltered_cut" ^
        --scan name=patrimonium path="C:/Users/.../patrimonium" ^
        --scan name=office      path="C:/Users/.../office_bill_clearer_version" ^
        --out tools/perf_charts_2026-05-08

Each --scan can be a single-storey scan (path is the run folder, OR the
parent containing a Run_* subfolder) or a multi-storey scan (path is the
parent containing Storey_*/Run_*).

Outputs an `out/` directory with one PNG per chart and a `data.json` dump
of every parsed quantity for re-use.

Dependencies: numpy + matplotlib (already installed for the pipeline).
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ──────────────────────────── PLY point count ────────────────────────────

def ply_vertex_count(path: str) -> int:
    """Read just the PLY header to extract the vertex count.  Avoids loading
    the full cloud (the pipeline already wrote it; we just need the count)."""
    if not os.path.isfile(path):
        return 0
    with open(path, "rb") as f:
        for raw in f:
            line = raw.decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex"):
                try:
                    return int(line.split()[2])
                except (IndexError, ValueError):
                    return 0
            if line == "end_header":
                break
    return 0


# ──────────────────────────── log parser ────────────────────────────

@dataclass
class IterRecovery:
    iters: int
    points: int
    walls_touched: int
    walls_total: int
    seconds: float


@dataclass
class WallRoughness:
    idx: int
    verdict: str        # "planar" | "borderline" | "non_planar"
    roughness: float
    thickness: float
    vertical: float
    npts: int
    threshold: float


@dataclass
class BinTiming:
    pass_label: str     # "pass2" | "pass3"
    azimuth_deg: int
    npts: int
    walls: int
    seconds: float


@dataclass
class StoreyData:
    label: str
    run_folder: str
    base_name: str
    # log-derived
    n_total: int = 0
    mean_spacing: float = float("nan")
    inlier_normal_alignment: float = float("nan")
    roughness_max_final: float = float("nan")
    roughness_scale: float = 1.0
    vertical_axis: str = "?"
    n_floor_cand: int = 0
    n_ceiling_cand: int = 0
    n_wall_cand: int = 0
    n_other_cand: int = 0
    walls_pass1: int = 0
    walls_pass2: int = 0
    walls_pass3: int = 0
    walls_lwall_post1: int = 0
    walls_lwall_final: int = 0
    walls_small: int = 0
    walls_spatial: int = 0
    walls_rest_cluster: int = 0
    walls_post_pipeline_spatial: int = 0
    iterative_recoveries: list[IterRecovery] = field(default_factory=list)
    wall_roughness: list[WallRoughness] = field(default_factory=list)
    bin_timings: list[BinTiming] = field(default_factory=list)
    stage_times: dict[str, float] = field(default_factory=dict)
    filters_removed: dict[str, tuple[int, int]] = field(default_factory=dict)
    thickness_split: int = 0
    wall_capture_kept: int = 0
    wall_capture_total: int = 0
    wall_capture_pct: float = float("nan")
    total_walls_final: int = 0
    processing_seconds: float = float("nan")
    instrumented: bool = False
    # plane_models.npy derived
    ransac_threshold: float = float("nan")
    dbscan_eps: float = float("nan")
    height_range: float = float("nan")
    floor_planes: int = 0
    ceiling_planes: int = 0
    wall_planes_arr: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    wall_inlier_counts: list[int] = field(default_factory=list)
    # PLY-derived counts
    n_floor: int = 0
    n_ceiling: int = 0
    n_walls: int = 0
    n_rest: int = 0


_RE_TOTAL = re.compile(r"RANSAC PIPELINE\s+—\s+([\d,]+)\s+points")
_RE_SPACING = re.compile(r"Local point spacing:\s+([0-9.]+)\s+m")
_RE_ALIGN = re.compile(r"INLIER_NORMAL_ALIGNMENT\s*=\s*([0-9.]+)")
_RE_ROUGH = re.compile(r"ROUGHNESS_MAX scaled\s+([0-9.]+)\s+→\s+([0-9.]+)\s+\(×([0-9.]+)")
_RE_VAXIS = re.compile(r"Vertical axis:\s+([XYZ])\s+\(range=([0-9.]+)\s+m")
_RE_FLOOR_C = re.compile(r"Floor candidates:\s+([\d,]+)")
_RE_CEIL_C = re.compile(r"Ceiling candidates:\s+([\d,]+)")
_RE_WALL_C = re.compile(r"Wall candidates:\s+([\d,]+)")
_RE_OTHER_C = re.compile(r"Other.*?:\s+([\d,]+)")
_RE_PASS1 = re.compile(r"PASS 1 RESULTS:\s+(\d+)\s+walls")
_RE_PASS2 = re.compile(r"PASS 2 RESULTS:\s+(\d+)\s+additional walls")
_RE_PASS3 = re.compile(r"PASS 3 RESULTS:\s+(\d+)\s+additional walls")
_RE_LWALL = re.compile(r"L-wall near wall \d+:")
_RE_SMALL_REC = re.compile(r"SMALL WALL RECOVERY:\s+(\d+)\s+wall\(s\) recovered")
_RE_SPATIAL_REC = re.compile(r"SPATIAL CLUSTER RECOVERY:\s+(\d+)\s+wall\(s\) recovered")
_RE_REST_REC = re.compile(r"REST CLUSTER WALL EXTRACTION:\s+(\d+)\s+wall\(s\) recovered")
_RE_POST_SPATIAL = re.compile(r"POST-PIPELINE SPATIAL CLUSTER RECOVERY")
_RE_ITER_REC = re.compile(
    r"Iterative recovery:\s+(\d+)\s+iteration\(s\),\s+([\d,]+)\s+points reclaimed across\s+(\d+)/(\d+)\s+walls\s+in\s+([0-9.]+)s"
)
_RE_WALL_ROUGH = re.compile(
    r"WALL_ROUGHNESS\s+wall=(\d+)\s+verdict=(\w+)\s+roughness=([0-9.]+)m\s+thickness=([0-9.]+)m\s+vertical=([0-9.]+)\s+npts=([\d,]+)\s+threshold=([0-9.]+)m"
)
_RE_BIN_TIMED = re.compile(
    r"Bin\s*~\s*(\d+)°:\s+([\d,]+)\s+pts\s+→\s+(\d+)\s+wall\(s\)?\s+\[([0-9.]+)s\]"
)
_RE_STAGE_TIME = re.compile(
    r"STAGE_TIME\s+stage=(\S+)\s+seconds=\s*([0-9.]+)\s+pct="
)
_RE_FILTER = re.compile(
    r"(Parallel furniture|Horizontal cap|Layer-stacking|Ceiling fixture|Surface roughness)\s+filter:\s+removed\s+(\d+)\s+surfaces?\s+\(([\d,]+)\s+pts\)"
)
_RE_FURN_EXTRACT = re.compile(
    r"Furniture extraction.*?removed\s+(\d+).*?\(([\d,]+)\s+pts\)"
)
_RE_THICK = re.compile(r"Thickness:\s+\d+\s+walls,\s+split\s+(\d+)")
_RE_CAPTURE = re.compile(
    r"Wall capture rate:\s+([\d,]+)\s+/\s+([\d,]+)\s+=\s+([0-9.]+)%"
)
_RE_TOTAL_WALLS = re.compile(r"Total walls:\s+(\d+)")
_RE_PROC_TIME = re.compile(r"Processing time:\s+([0-9.]+)\s*s")


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def parse_ransac_log(path: str) -> dict:
    """Parse a per-storey ransac.log into a flat dict of measurements.
    Robust to logs without the new instrumentation (older runs)."""
    out: dict = {
        "iterative_recoveries": [],
        "wall_roughness": [],
        "bin_timings": [],
        "stage_times": {},
        "filters_removed": {},
    }
    if not os.path.isfile(path):
        return out

    pass_label = "pass1"  # current pass for binning bin lines
    n_lwall_post1 = 0
    n_lwall_final = 0
    in_lwall_post1 = False
    in_lwall_final = False

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            # State markers for L-wall sweeps
            if "L-WALL ADJACENCY SWEEP (post pass 1)" in line:
                in_lwall_post1 = True
                in_lwall_final = False
                continue
            if "L-WALL ADJACENCY SWEEP (final)" in line:
                in_lwall_post1 = False
                in_lwall_final = True
                continue
            if "PASS 2:" in line:
                pass_label = "pass2"
                in_lwall_post1 = False
            if "PASS 3:" in line:
                pass_label = "pass3"
            if _RE_LWALL.search(line):
                if in_lwall_post1:
                    n_lwall_post1 += 1
                elif in_lwall_final:
                    n_lwall_final += 1

            m = _RE_TOTAL.search(line)
            if m: out["n_total"] = _to_int(m.group(1)); continue
            m = _RE_SPACING.search(line)
            if m: out["mean_spacing"] = float(m.group(1)); continue
            m = _RE_ALIGN.search(line)
            if m: out["inlier_normal_alignment"] = float(m.group(1)); continue
            m = _RE_ROUGH.search(line)
            if m:
                out["roughness_max_final"] = float(m.group(2))
                out["roughness_scale"] = float(m.group(3))
                continue
            m = _RE_VAXIS.search(line)
            if m: out["vertical_axis"] = m.group(1); continue
            m = _RE_FLOOR_C.search(line)
            if m: out["n_floor_cand"] = _to_int(m.group(1)); continue
            m = _RE_CEIL_C.search(line)
            if m: out["n_ceiling_cand"] = _to_int(m.group(1)); continue
            m = _RE_WALL_C.search(line)
            if m: out["n_wall_cand"] = _to_int(m.group(1)); continue
            m = _RE_OTHER_C.search(line)
            if m and "Other" in line: out["n_other_cand"] = _to_int(m.group(1)); continue
            m = _RE_PASS1.search(line)
            if m: out["walls_pass1"] = int(m.group(1)); continue
            m = _RE_PASS2.search(line)
            if m: out["walls_pass2"] = int(m.group(1)); continue
            m = _RE_PASS3.search(line)
            if m: out["walls_pass3"] = int(m.group(1)); continue
            m = _RE_SMALL_REC.search(line)
            if m: out["walls_small"] = int(m.group(1)); continue
            m = _RE_SPATIAL_REC.search(line)
            if m: out["walls_spatial"] = int(m.group(1)); continue
            m = _RE_REST_REC.search(line)
            if m: out["walls_rest_cluster"] = int(m.group(1)); continue
            m = _RE_ITER_REC.search(line)
            if m:
                out["iterative_recoveries"].append(IterRecovery(
                    iters=int(m.group(1)),
                    points=_to_int(m.group(2)),
                    walls_touched=int(m.group(3)),
                    walls_total=int(m.group(4)),
                    seconds=float(m.group(5)),
                ))
                continue
            m = _RE_WALL_ROUGH.search(line)
            if m:
                out["wall_roughness"].append(WallRoughness(
                    idx=int(m.group(1)),
                    verdict=m.group(2),
                    roughness=float(m.group(3)),
                    thickness=float(m.group(4)),
                    vertical=float(m.group(5)),
                    npts=_to_int(m.group(6)),
                    threshold=float(m.group(7)),
                ))
                continue
            m = _RE_BIN_TIMED.search(line)
            if m:
                out["bin_timings"].append(BinTiming(
                    pass_label=pass_label,
                    azimuth_deg=int(m.group(1)),
                    npts=_to_int(m.group(2)),
                    walls=int(m.group(3)),
                    seconds=float(m.group(4)),
                ))
                continue
            m = _RE_STAGE_TIME.search(line)
            if m:
                out["stage_times"][m.group(1)] = float(m.group(2))
                continue
            m = _RE_FILTER.search(line)
            if m:
                out["filters_removed"][m.group(1)] = (int(m.group(2)), _to_int(m.group(3)))
                continue
            m = _RE_THICK.search(line)
            if m: out["thickness_split"] = int(m.group(1)); continue
            m = _RE_CAPTURE.search(line)
            if m:
                out["wall_capture_kept"] = _to_int(m.group(1))
                out["wall_capture_total"] = _to_int(m.group(2))
                out["wall_capture_pct"] = float(m.group(3))
                continue
            m = _RE_TOTAL_WALLS.search(line)
            if m: out["total_walls_final"] = int(m.group(1)); continue
            m = _RE_PROC_TIME.search(line)
            if m: out["processing_seconds"] = float(m.group(1)); continue

    out["walls_lwall_post1"] = n_lwall_post1
    out["walls_lwall_final"] = n_lwall_final
    out["instrumented"] = bool(out["stage_times"]) or bool(out["wall_roughness"])
    return out


# ──────────────────────────── plane_models.npy loader ────────────────────────────

def load_plane_models(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    obj = np.load(path, allow_pickle=True).item()
    out = {
        "ransac_threshold": float(obj.get("threshold", float("nan"))),
        "dbscan_eps": float(obj.get("dbscan_eps", float("nan"))),
        "height_range": float(obj.get("height_range", float("nan"))),
    }
    floor = obj.get("floor_planes", [])
    ceil_ = obj.get("ceiling_planes", [])
    wall = obj.get("wall_planes", [])
    out["floor_planes"] = len(floor)
    out["ceiling_planes"] = len(ceil_)
    if wall:
        eqs = np.array([list(p[0]) for p in wall], dtype=float)
        cnts = [int(p[1]) for p in wall] if len(wall[0]) > 1 else [0] * len(wall)
    else:
        eqs = np.zeros((0, 4))
        cnts = []
    out["wall_planes_arr"] = eqs
    out["wall_inlier_counts"] = cnts
    return out


# ──────────────────────────── storey discovery ────────────────────────────

def find_run_folders(scan_path: str) -> list[str]:
    """A scan_path may be a Run_* folder, a folder containing one Run_*,
    or a multi-storey folder with Storey_*/Run_*."""
    sp = os.path.abspath(scan_path)
    if os.path.basename(sp).startswith("Run_") and os.path.isdir(sp):
        return [sp]
    runs = sorted(glob.glob(os.path.join(sp, "Run_*")))
    if runs:
        return [runs[-1]]  # most recent
    storeys = sorted(glob.glob(os.path.join(sp, "Storey_*")))
    out = []
    for st in storeys:
        sub = sorted(glob.glob(os.path.join(st, "Run_*")))
        if sub:
            out.append(sub[-1])
    return out


def _ransac_artifact_dir(run_folder: str) -> str:
    """New layout puts RANSAC PLYs under stages/ransac/; legacy keeps them flat."""
    sub = os.path.join(run_folder, "stages", "ransac")
    return sub if os.path.isdir(sub) else run_folder


def _logs_artifact_dir(run_folder: str) -> str:
    sub = os.path.join(run_folder, "logs")
    return sub if os.path.isdir(sub) else run_folder


def infer_base_name(run_folder: str) -> str:
    rd = _ransac_artifact_dir(run_folder)
    floor_match = glob.glob(os.path.join(rd, "*_floor.ply"))
    if floor_match:
        return os.path.basename(floor_match[0])[:-len("_floor.ply")]
    return os.path.basename(os.path.dirname(run_folder))


def load_storey(run_folder: str, label: str) -> StoreyData:
    base = infer_base_name(run_folder)
    rd = _ransac_artifact_dir(run_folder)
    ld = _logs_artifact_dir(run_folder)
    log_data = parse_ransac_log(os.path.join(ld, "ransac.log"))
    pm = load_plane_models(os.path.join(rd, f"{base}_plane_models.npy"))
    sd = StoreyData(label=label, run_folder=run_folder, base_name=base)
    for k, v in log_data.items():
        if hasattr(sd, k):
            setattr(sd, k, v)
    for k, v in pm.items():
        if hasattr(sd, k):
            setattr(sd, k, v)
    sd.n_floor = ply_vertex_count(os.path.join(rd, f"{base}_floor.ply"))
    sd.n_ceiling = ply_vertex_count(os.path.join(rd, f"{base}_ceiling.ply"))
    sd.n_walls = ply_vertex_count(os.path.join(rd, f"{base}_walls.ply"))
    sd.n_rest = ply_vertex_count(os.path.join(rd, f"{base}_rest.ply"))
    return sd


@dataclass
class Scan:
    name: str
    storeys: list[StoreyData]
    multistorey_meta: Optional[dict] = None
    parallel_actual_s: float = float("nan")
    parallel_workers: int = 0


def load_scan(name: str, scan_path: str) -> Scan:
    runs = find_run_folders(scan_path)
    if not runs:
        print(f"[warn] no Run_* folder found under {scan_path}", file=sys.stderr)
        return Scan(name=name, storeys=[])
    storeys = []
    if len(runs) == 1:
        storeys.append(load_storey(runs[0], label=name))
    else:
        for i, rf in enumerate(runs, 1):
            storeys.append(load_storey(rf, label=f"{name}/S{i}"))
    s = Scan(name=name, storeys=storeys)
    meta_glob = glob.glob(os.path.join(scan_path, "*_multistorey_meta.npy"))
    if meta_glob:
        try:
            mm = np.load(meta_glob[0], allow_pickle=True).item()
            s.multistorey_meta = {k: (v.tolist() if hasattr(v, "tolist") else v)
                                   for k, v in mm.items()}
            s.parallel_actual_s = float(mm.get("process_time_seconds", float("nan")))
            s.parallel_workers = int(mm.get("parallel_workers", 0))
        except Exception as e:
            print(f"[warn] could not read multistorey meta: {e}", file=sys.stderr)
    return s


# ──────────────────────────── health-check (mirrors evaluate.py) ────────────────────────────

def health_indicators(sd: StoreyData) -> dict:
    n_total = max(1, sd.n_floor + sd.n_ceiling + sd.n_walls + sd.n_rest)
    rest_ratio = sd.n_rest / n_total
    return {
        "floor_pts_ok": sd.n_floor >= 1000,
        "ceiling_pts_ok": sd.n_ceiling >= 1000,
        "wall_pts_ok": sd.n_walls >= 5000,
        "wall_planes_ok": len(sd.wall_planes_arr) >= 2,
        "height_ok": (1.5 <= sd.height_range <= 6.0) if not np.isnan(sd.height_range) else False,
        "rest_ratio_ok": rest_ratio <= 0.70,
        "_rest_ratio": rest_ratio,
    }


def overall_grade(ind: dict) -> str:
    keys = ["floor_pts_ok", "ceiling_pts_ok", "wall_pts_ok",
            "wall_planes_ok", "height_ok", "rest_ratio_ok"]
    n_pass = sum(int(ind[k]) for k in keys)
    if n_pass == 6: return "PASS"
    if n_pass >= 4: return "WARN"
    return "FAIL"


# ──────────────────────────── chart helpers ────────────────────────────

def all_storeys(scans: list[Scan]) -> list[StoreyData]:
    out = []
    for s in scans:
        out.extend(s.storeys)
    return out


def style_axes(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontsize=12, fontweight="bold")
    if xlabel: ax.set_xlabel(xlabel, fontsize=10)
    if ylabel: ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3, linewidth=0.5)


# ──────────────────────────── 8 charts ────────────────────────────

def chart1_point_budget(scans, out_path):
    storeys = all_storeys(scans)
    if not storeys:
        return
    labels = [s.label for s in storeys]
    floors = np.array([s.n_floor for s in storeys])
    ceils = np.array([s.n_ceiling for s in storeys])
    walls = np.array([s.n_walls for s in storeys])
    rests = np.array([s.n_rest for s in storeys])
    totals = np.maximum(floors + ceils + walls + rests, 1)
    pct = lambda a: 100.0 * a / totals

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, max(3.5, 0.45 * len(labels) + 1.2)))
    y = np.arange(len(labels))

    axL.barh(y, floors, color="#4F8B3A", label="floor", edgecolor="white")
    axL.barh(y, ceils, left=floors, color="#3A6B8B", label="ceiling", edgecolor="white")
    axL.barh(y, walls, left=floors + ceils, color="#B07D2F", label="walls", edgecolor="white")
    axL.barh(y, rests, left=floors + ceils + walls, color="#8B3A4F", label="rest", edgecolor="white")
    axL.set_yticks(y); axL.set_yticklabels(labels)
    axL.invert_yaxis()
    axL.legend(loc="lower right", fontsize=8)
    style_axes(axL, "Stage 2 point classification — counts", "points", "")

    axR.barh(y, pct(floors), color="#4F8B3A", label="floor")
    axR.barh(y, pct(ceils), left=pct(floors), color="#3A6B8B", label="ceiling")
    axR.barh(y, pct(walls), left=pct(floors + ceils), color="#B07D2F", label="walls")
    axR.barh(y, pct(rests), left=pct(floors + ceils + walls), color="#8B3A4F", label="rest")
    axR.axvline(x=70, color="red", linewidth=1.0, linestyle="--", alpha=0.7)
    axR.text(70, len(labels) - 0.5, "  REST ≤ 70% (health limit)",
             color="red", fontsize=8, va="bottom")
    axR.set_yticks(y); axR.set_yticklabels(labels)
    axR.set_xlim(0, 100)
    axR.invert_yaxis()
    style_axes(axR, "Stage 2 point classification — percentage", "% of total", "")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def chart2_wall_cascade(scans, out_path):
    storeys = all_storeys(scans)
    if not storeys: return
    sources = [
        ("Pass 1 strict",     "walls_pass1",          "#1f5d8b"),
        ("L-wall post-1",     "walls_lwall_post1",    "#2876a3"),
        ("Pass 2 medium",     "walls_pass2",          "#3492bf"),
        ("Pass 3 relaxed",    "walls_pass3",          "#5cb1d6"),
        ("L-wall final",      "walls_lwall_final",    "#7fc7e5"),
        ("Small-wall recovery", "walls_small",        "#a87f3a"),
        ("Spatial-cluster recovery", "walls_spatial", "#c4953f"),
        ("REST-cluster walls", "walls_rest_cluster",  "#d8a64f"),
    ]
    filters = [
        ("Furniture-extraction",     "Surface roughness", "#b13a3a"),
        ("Parallel-furniture filter", "Parallel furniture", "#c45151"),
        ("Horizontal-cap filter",     "Horizontal cap",     "#d57272"),
        ("Layer-stacking filter",     "Layer-stacking",     "#e09494"),
        ("Ceiling-fixture filter",    "Ceiling fixture",    "#eab2b2"),
    ]
    labels = [s.label for s in storeys]
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(labels) + 4), 6))
    x = np.arange(len(labels))
    width = 0.85

    bottoms = np.zeros(len(labels))
    for label, attr, color in sources:
        vals = np.array([getattr(s, attr) for s in storeys])
        ax.bar(x, vals, width, bottom=bottoms, color=color, label=label, edgecolor="white", linewidth=0.4)
        bottoms += vals

    # Filter rejections drawn as negative offsets BELOW the bar baseline
    bottoms_neg = np.zeros(len(labels))
    for label, key, color in filters:
        vals = np.array([s.filters_removed.get(key, (0, 0))[0] for s in storeys])
        if vals.sum() == 0:
            continue
        ax.bar(x, -vals, width, bottom=bottoms_neg, color=color, label=label,
               edgecolor="white", linewidth=0.4, hatch="//")
        bottoms_neg -= vals

    final_walls = np.array([s.total_walls_final for s in storeys])
    for xi, fw in zip(x, final_walls):
        ax.text(xi, bottoms[list(x).index(xi)] + 1, f"final={fw}",
                ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    style_axes(ax, "Wall-detection cascade — walls added (top) / rejected by filter (bottom)",
               "", "wall count (Δ)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def chart3_stage_timing(scans, out_path):
    storeys = [s for s in all_storeys(scans) if s.stage_times]
    if not storeys:
        # fall back to flat totals
        storeys = all_storeys(scans)
        labels = [s.label for s in storeys]
        totals = [s.processing_seconds for s in storeys]
        fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(labels) + 3), 4.5))
        ax.barh(labels, totals, color="#999")
        ax.invert_yaxis()
        style_axes(ax, "Per-storey wall-clock time (no stage instrumentation)",
                   "seconds", "")
        plt.tight_layout(); plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()
        return

    # Determine stable stage order (max of any storey)
    stage_order_master = [
        "pass1_strict", "recovery_first", "lwall_post_pass1",
        "pass2_medium", "recovery_second",
        "pass3_relaxed", "recovery_third", "lwall_final",
        "small_wall_recovery", "spatial_cluster_recovery", "rest_cluster_walls",
        "thickness_filter", "furniture_extraction",
        "parallel_filter", "roughness_filter_pre", "recovery_final",
    ]
    palette = plt.cm.tab20(np.linspace(0, 1, len(stage_order_master)))

    labels = [s.label for s in storeys]
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(labels) + 4), 5.5))
    y = np.arange(len(labels))
    bottoms = np.zeros(len(labels))
    for color, stage in zip(palette, stage_order_master):
        vals = np.array([s.stage_times.get(stage, 0.0) for s in storeys])
        ax.barh(y, vals, left=bottoms, color=color, edgecolor="white", linewidth=0.3, label=stage)
        bottoms += vals

    # totals annotation
    totals = np.array([s.stage_times.get("extract_walls_total",
                       sum(v for k, v in s.stage_times.items())) for s in storeys])
    proc_totals = np.array([s.processing_seconds for s in storeys])
    for yi, ew, pt in zip(y, totals, proc_totals):
        ax.text(ew + 0.3, yi, f"  ew={ew:.1f}s  ·  proc={pt:.0f}s",
                va="center", fontsize=8)

    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=7, ncol=2, framealpha=0.9)
    style_axes(ax, "extract_walls() per-stage timing breakdown (A4)",
               "seconds", "")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def chart4_speedup(scans, out_path):
    multi = [s for s in scans if s.multistorey_meta and len(s.storeys) > 1]
    if not multi:
        # placeholder figure
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No multi-storey runs in bundle\n(speedup chart skipped)",
                ha="center", va="center", fontsize=11)
        ax.axis("off")
        plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()
        return

    names = [s.name for s in multi]
    seq_est = [sum(st.processing_seconds for st in s.storeys) for s in multi]
    par_actual = [s.parallel_actual_s for s in multi]
    workers = [s.parallel_workers for s in multi]
    speedup = [se / pa if pa > 0 else 0.0 for se, pa in zip(seq_est, par_actual)]

    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(names) + 3), 5))
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w/2, seq_est, w, color="#666", label="sequential estimate (Σ storey times)")
    ax.bar(x + w/2, par_actual, w, color="#1f78b4",
           label="parallel actual (multistorey_meta)")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("seconds")
    style_axes(ax, "Multi-storey parallel speedup", "", "seconds")

    ax2 = ax.twinx()
    ax2.plot(x, speedup, color="red", marker="o", linewidth=2, label="speedup ×")
    for xi, sp, w_ in zip(x, speedup, workers):
        ax2.annotate(f"{sp:.2f}×  (workers={w_})",
                     (xi, sp), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=9, color="red", fontweight="bold")
    ax2.set_ylabel("speedup ×", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.set_ylim(0, max(speedup + workers) * 1.25)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def chart5_adaptivity(scans, out_path):
    storeys = all_storeys(scans)
    if not storeys: return
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))

    # LEFT panel: spacing vs threshold, color = align, size = n_total
    sp = np.array([s.mean_spacing for s in storeys])
    th = np.array([s.ransac_threshold for s in storeys])
    al = np.array([s.inlier_normal_alignment for s in storeys])
    nt = np.array([s.n_total for s in storeys])
    sizes = 50 + 250 * (nt / max(nt.max(), 1))
    sc = axL.scatter(sp, th, c=al, s=sizes, cmap="viridis", edgecolors="black",
                     linewidth=0.6, alpha=0.85)
    for s, sx, sy in zip(storeys, sp, th):
        if not np.isnan(sx) and not np.isnan(sy):
            axL.annotate(s.label, (sx, sy), xytext=(5, 4),
                         textcoords="offset points", fontsize=8)
    cb = plt.colorbar(sc, ax=axL); cb.set_label("INLIER_NORMAL_ALIGNMENT", fontsize=9)
    axL.set_xscale("log")
    style_axes(axL, "Adaptive RANSAC threshold vs point spacing",
               "mean_spacing (m, log)", "RANSAC_THRESHOLD (m)")

    # RIGHT panel: roughness scaling
    rs_scale = np.array([s.roughness_scale for s in storeys])
    rs_final = np.array([s.roughness_max_final for s in storeys])
    bar_x = np.arange(len(storeys))
    colors = ["#c44" if v > 1.01 else "#888" for v in rs_scale]
    axR.bar(bar_x, rs_scale, color=colors, edgecolor="white")
    for x, v, fv in zip(bar_x, rs_scale, rs_final):
        axR.text(x, v + 0.01, f"×{v:.2f}\n→{fv:.3f}", ha="center", fontsize=8)
    axR.set_xticks(bar_x); axR.set_xticklabels([s.label for s in storeys],
                                                 rotation=20, ha="right")
    axR.axhline(1.0, color="black", linewidth=0.7, linestyle="--")
    axR.text(len(storeys) - 0.5, 1.02, "no scaling (1.00×)", fontsize=8, color="gray")
    style_axes(axR, "Adaptive ROUGHNESS_MAX scaling (Gaussian-splat branch)",
               "", "scale factor")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def chart6_health(scans, out_path):
    storeys = all_storeys(scans)
    if not storeys: return
    cols = ["floor_pts_ok", "ceiling_pts_ok", "wall_pts_ok",
            "wall_planes_ok", "height_ok", "rest_ratio_ok"]
    col_labels = ["floor pts\n≥ 1k", "ceiling pts\n≥ 1k", "wall pts\n≥ 5k",
                  "wall planes\n≥ 2", "height\n1.5–6 m", "REST ≤ 70%"]

    grid = np.zeros((len(storeys), len(cols)))
    annotations = np.empty((len(storeys), len(cols) + 1), dtype=object)
    grades = []
    for i, s in enumerate(storeys):
        ind = health_indicators(s)
        for j, c in enumerate(cols):
            grid[i, j] = 1.0 if ind[c] else 0.0
        # numeric annotations
        annotations[i, 0] = f"{s.n_floor:,}"
        annotations[i, 1] = f"{s.n_ceiling:,}"
        annotations[i, 2] = f"{s.n_walls:,}"
        annotations[i, 3] = f"{len(s.wall_planes_arr)}"
        annotations[i, 4] = f"{s.height_range:.2f}m" if not np.isnan(s.height_range) else "—"
        annotations[i, 5] = f"{ind['_rest_ratio']*100:.1f}%"
        annotations[i, 6] = overall_grade(ind)
        grades.append(annotations[i, 6])

    fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(cols) + 3),
                                     max(2.5, 0.5 * len(storeys) + 1)))
    cmap = matplotlib.colors.ListedColormap(["#c44a4a", "#3aa55b"])
    ax.imshow(grid, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    grade_colors = {"PASS": "#3aa55b", "WARN": "#d8a64f", "FAIL": "#c44a4a"}
    # annotations
    for i in range(len(storeys)):
        for j in range(len(cols)):
            ax.text(j, i, annotations[i, j], ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")
        ax.text(len(cols) + 0.05, i, annotations[i, -1],
                ha="left", va="center", fontsize=10, fontweight="bold",
                color=grade_colors.get(grades[i], "black"))

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(range(len(storeys)))
    ax.set_yticklabels([s.label for s in storeys], fontsize=9)
    ax.set_xlim(-0.5, len(cols) - 0.5 + 1.6)
    style_axes(ax, "RANSAC health-grade dashboard", "", "")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def chart7_plane_geometry(scans, out_path):
    storeys = all_storeys(scans)
    if not storeys: return
    n = len(storeys)
    fig = plt.figure(figsize=(max(11, 5 * n // 2 + 5), 4.0 * ((n + 1) // 2 + 0.2)))
    # 2 columns (azimuth rose, verticality hist) per row, one row per storey
    for i, s in enumerate(storeys):
        if len(s.wall_planes_arr) == 0:
            continue
        # Determine vertical axis index from log info if available
        vidx = {"X": 0, "Y": 1, "Z": 2}.get(s.vertical_axis, 2)
        normals = s.wall_planes_arr[:, :3]
        norms = np.linalg.norm(normals, axis=1)
        norms[norms < 1e-9] = 1.0
        normals = normals / norms[:, None]
        # azimuth in horizontal plane (strip vertical component)
        h_axes = [k for k in range(3) if k != vidx]
        az = np.arctan2(normals[:, h_axes[1]], normals[:, h_axes[0]])
        # fold to [0, 180) since walls are direction-agnostic
        az_deg = np.degrees(az) % 180
        verticality = np.abs(normals[:, vidx])
        weights = (np.array(s.wall_inlier_counts, dtype=float)
                   if s.wall_inlier_counts else np.ones(len(normals)))

        # AZIMUTH polar
        ax_polar = fig.add_subplot(n, 2, 2 * i + 1, projection="polar")
        bins = np.arange(0, 181, 15)
        hist, _ = np.histogram(az_deg, bins=bins, weights=weights)
        theta = np.deg2rad(bins[:-1] + 7.5)
        ax_polar.bar(theta, hist, width=np.deg2rad(15),
                     color="#1f78b4", edgecolor="white", alpha=0.85)
        # also mirror to 180-360 for visual symmetry
        ax_polar.bar(theta + np.pi, hist, width=np.deg2rad(15),
                     color="#1f78b4", edgecolor="white", alpha=0.45)
        ax_polar.set_theta_zero_location("E")
        ax_polar.set_theta_direction(-1)
        ax_polar.set_rticks([])
        ax_polar.set_title(f"{s.label}: wall azimuths\n(weighted by inliers)",
                           fontsize=10, fontweight="bold")

        # VERTICALITY histogram
        ax_hist = fig.add_subplot(n, 2, 2 * i + 2)
        ax_hist.hist(verticality, bins=np.linspace(0, 0.5, 21),
                     color="#33a02c", edgecolor="white")
        ax_hist.axvline(0.10, color="red", linestyle="--", linewidth=1,
                        label="warning (>0.10)")
        ax_hist.legend(loc="upper right", fontsize=8)
        style_axes(ax_hist, f"{s.label}: wall verticality |n_v|",
                   "|n_vertical|", "wall count")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def chart8_recoveries_filters(scans, out_path):
    storeys = all_storeys(scans)
    if not storeys: return
    labels = [s.label for s in storeys]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(max(11, 1.4 * len(labels) + 6), 6))

    # LEFT: stacked bar of wall sources
    sources = [
        ("Pass 1",                "walls_pass1",          "#1f5d8b"),
        ("Pass 2",                "walls_pass2",          "#3492bf"),
        ("Pass 3",                "walls_pass3",          "#7fc7e5"),
        ("L-wall (post-1+final)", None,                   "#a5d3e6"),
        ("Small-wall",            "walls_small",          "#a87f3a"),
        ("Spatial-cluster",       "walls_spatial",        "#c4953f"),
        ("REST-cluster",          "walls_rest_cluster",   "#d8a64f"),
    ]
    x = np.arange(len(labels))
    bottoms = np.zeros(len(labels))
    for name, attr, color in sources:
        if attr is None:
            vals = np.array([s.walls_lwall_post1 + s.walls_lwall_final for s in storeys])
        else:
            vals = np.array([getattr(s, attr) for s in storeys])
        axL.bar(x, vals, bottom=bottoms, color=color, label=name,
                edgecolor="white", linewidth=0.4)
        bottoms += vals
    # Iterative-recovery total point reclamation as text annotation per bar
    for xi, s in zip(x, storeys):
        rec_pts = sum(r.points for r in s.iterative_recoveries)
        axL.text(xi, bottoms[xi] + 0.5,
                 f"iter:{rec_pts:,}p" if rec_pts else "iter:?",
                 ha="center", fontsize=8, color="#444")
    axL.set_xticks(x); axL.set_xticklabels(labels, rotation=20, ha="right")
    axL.legend(loc="upper right", fontsize=7)
    style_axes(axL, "Wall sources by mechanism (panel A)", "", "walls added")

    # RIGHT: stacked bar of filter rejections
    filters = [
        ("Thickness-split",  None,                   "#777"),
        ("Parallel",         "Parallel furniture",   "#c45151"),
        ("Horizontal cap",   "Horizontal cap",       "#d57272"),
        ("Layer-stacking",   "Layer-stacking",       "#e09494"),
        ("Ceiling fixture",  "Ceiling fixture",      "#eab2b2"),
        ("Roughness",        "Surface roughness",    "#f0d8d8"),
    ]
    bottoms = np.zeros(len(labels))
    for name, key, color in filters:
        if key is None:
            vals = np.array([s.thickness_split for s in storeys])
        else:
            vals = np.array([s.filters_removed.get(key, (0, 0))[0] for s in storeys])
        axR.bar(x, vals, bottom=bottoms, color=color, label=name,
                edgecolor="white", linewidth=0.4)
        bottoms += vals
    axR.set_xticks(x); axR.set_xticklabels(labels, rotation=20, ha="right")
    axR.legend(loc="upper right", fontsize=7)
    style_axes(axR, "Surfaces rejected by filter (panel B)", "", "surfaces removed")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


# ──────────────────────────── extras: roughness histogram ────────────────────────────

def chart_extra_roughness(scans, out_path):
    """Bonus chart: full roughness/verticality distribution from C6
    instrumentation, when available."""
    storeys = [s for s in all_storeys(scans) if s.wall_roughness]
    if not storeys:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No WALL_ROUGHNESS lines found\n(C6 instrumentation absent)",
                ha="center", va="center", fontsize=10)
        ax.axis("off")
        plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(storeys)))
    for color, s in zip(colors, storeys):
        roughs = np.array([w.roughness for w in s.wall_roughness])
        ax.hist(roughs, bins=np.linspace(0, 0.10, 25), histtype="step",
                color=color, linewidth=1.6, label=s.label)
        thr = s.wall_roughness[0].threshold
        ax.axvline(thr, color=color, linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("mean point-to-plane distance (m)")
    ax.set_ylabel("wall count")
    ax.legend(fontsize=8)
    style_axes(ax, "Wall roughness distribution per scan (C6)", "roughness (m)", "count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


# ──────────────────────────── data dump ────────────────────────────

def storey_to_dict(s: StoreyData) -> dict:
    d = {
        "label": s.label, "run_folder": s.run_folder, "base_name": s.base_name,
        "n_total": s.n_total, "mean_spacing": s.mean_spacing,
        "inlier_normal_alignment": s.inlier_normal_alignment,
        "roughness_max_final": s.roughness_max_final,
        "roughness_scale": s.roughness_scale,
        "vertical_axis": s.vertical_axis,
        "n_floor_cand": s.n_floor_cand, "n_ceiling_cand": s.n_ceiling_cand,
        "n_wall_cand": s.n_wall_cand, "n_other_cand": s.n_other_cand,
        "walls_pass1": s.walls_pass1, "walls_pass2": s.walls_pass2,
        "walls_pass3": s.walls_pass3,
        "walls_lwall_post1": s.walls_lwall_post1,
        "walls_lwall_final": s.walls_lwall_final,
        "walls_small": s.walls_small, "walls_spatial": s.walls_spatial,
        "walls_rest_cluster": s.walls_rest_cluster,
        "iterative_recoveries": [
            {"iters": r.iters, "points": r.points,
             "walls_touched": r.walls_touched, "walls_total": r.walls_total,
             "seconds": r.seconds} for r in s.iterative_recoveries],
        "wall_roughness_count": len(s.wall_roughness),
        "wall_roughness_summary": (
            {"mean": float(np.mean([w.roughness for w in s.wall_roughness])),
             "median": float(np.median([w.roughness for w in s.wall_roughness])),
             "p95": float(np.percentile([w.roughness for w in s.wall_roughness], 95)),
             "n_planar": sum(1 for w in s.wall_roughness if w.verdict == "planar"),
             "n_borderline": sum(1 for w in s.wall_roughness if w.verdict == "borderline"),
             "n_non_planar": sum(1 for w in s.wall_roughness if w.verdict == "non_planar")}
            if s.wall_roughness else None),
        "bin_timings_count": len(s.bin_timings),
        "stage_times": s.stage_times,
        "filters_removed": {k: list(v) for k, v in s.filters_removed.items()},
        "thickness_split": s.thickness_split,
        "wall_capture_kept": s.wall_capture_kept,
        "wall_capture_total": s.wall_capture_total,
        "wall_capture_pct": s.wall_capture_pct,
        "total_walls_final": s.total_walls_final,
        "processing_seconds": s.processing_seconds,
        "instrumented": s.instrumented,
        "ransac_threshold": s.ransac_threshold,
        "dbscan_eps": s.dbscan_eps, "height_range": s.height_range,
        "floor_planes": s.floor_planes, "ceiling_planes": s.ceiling_planes,
        "wall_plane_count": len(s.wall_planes_arr),
        "wall_inlier_counts": s.wall_inlier_counts,
        "n_floor": s.n_floor, "n_ceiling": s.n_ceiling,
        "n_walls": s.n_walls, "n_rest": s.n_rest,
    }
    return d


# ──────────────────────────── CLI ────────────────────────────

def parse_scan_args(arglist: list[str]) -> list[Scan]:
    """--scan name=X path=Y can appear multiple times.  Each token after
    --scan is a key=value pair until the next --scan (or end of args)."""
    scans = []
    i = 0
    while i < len(arglist):
        tok = arglist[i]
        if tok != "--scan":
            i += 1; continue
        i += 1
        kv = {}
        while i < len(arglist) and not arglist[i].startswith("--"):
            if "=" in arglist[i]:
                k, v = arglist[i].split("=", 1)
                kv[k.strip()] = v.strip().strip('"').strip("'")
            i += 1
        if "name" in kv and "path" in kv:
            scans.append((kv["name"], kv["path"]))
    return scans


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True,
                    help="Output directory for charts + data.json")
    ap.add_argument("--scan", action="append", default=[],
                    help=("Repeat to add a scan: --scan name=X path=Y. "
                          "path may be a Run_* folder, a folder containing one "
                          "Run_*, or a multi-storey folder with Storey_*."))
    args, extras = ap.parse_known_args()

    scan_specs = []
    # Argparse with --scan as a key=value pair per call:
    for sp in args.scan:
        if "name=" not in sp or "path=" not in sp:
            print(f"[err] bad --scan spec '{sp}'; want name=X path=Y", file=sys.stderr)
            continue
        kv = {}
        for tok in re.findall(r'(\w+)=(?:"([^"]*)"|(\S+))', sp):
            kv[tok[0]] = tok[1] or tok[2]
        scan_specs.append((kv["name"], kv["path"]))

    if not scan_specs:
        ap.error("no --scan args; pass at least one --scan name=X path=Y")

    os.makedirs(args.out, exist_ok=True)
    print(f"Output directory: {args.out}")

    scans: list[Scan] = []
    for name, path in scan_specs:
        print(f"  loading scan '{name}' from {path} ...")
        sc = load_scan(name, path)
        scans.append(sc)
        for st in sc.storeys:
            warn = "" if st.instrumented else " [no A4/C6 instrumentation]"
            print(f"    {st.label}: {st.n_total:,} pts, "
                  f"{st.total_walls_final} walls, "
                  f"proc={st.processing_seconds:.1f}s{warn}")

    print("\nProducing charts ...")
    chart1_point_budget(scans, os.path.join(args.out, "01_point_budget.png"))
    chart2_wall_cascade(scans, os.path.join(args.out, "02_wall_cascade.png"))
    chart3_stage_timing(scans, os.path.join(args.out, "03_stage_timing.png"))
    chart4_speedup(scans, os.path.join(args.out, "04_speedup.png"))
    chart5_adaptivity(scans, os.path.join(args.out, "05_adaptivity.png"))
    chart6_health(scans, os.path.join(args.out, "06_health.png"))
    chart7_plane_geometry(scans, os.path.join(args.out, "07_plane_geometry.png"))
    chart8_recoveries_filters(scans, os.path.join(args.out, "08_recoveries_filters.png"))
    chart_extra_roughness(scans, os.path.join(args.out, "09_extra_roughness.png"))

    # Dump data.json
    payload = {
        "scans": [
            {
                "name": s.name,
                "n_storeys": len(s.storeys),
                "multistorey_meta": s.multistorey_meta,
                "parallel_actual_s": s.parallel_actual_s,
                "parallel_workers": s.parallel_workers,
                "storeys": [storey_to_dict(st) for st in s.storeys],
            } for s in scans
        ]
    }

    def _default(o):
        if isinstance(o, (np.integer, np.int64, np.int32)): return int(o)
        if isinstance(o, (np.floating, np.float64, np.float32)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)

    with open(os.path.join(args.out, "data.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=_default)
    print(f"\nDone. {len(scans)} scan(s), "
          f"{sum(len(s.storeys) for s in scans)} storey(s) processed.")
    print(f"Charts: {args.out}/01..09_*.png")
    print(f"Data:   {args.out}/data.json")


if __name__ == "__main__":
    main()
