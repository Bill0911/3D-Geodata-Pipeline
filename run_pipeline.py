"""
3D Geodata Pipeline — Preprocessing → RANSAC → Clustering → Region Growing.

Usage
-----
    python run_pipeline.py                      # auto: bracket defaults, no prompts
    python run_pipeline.py --tune               # tune: prompt for knobs + all gates on
    python run_pipeline.py --params params.json # params: load saved knobs, no prompts

Auto mode
---------
File picker opens, pipeline runs end-to-end unattended. Voxel size and filter
params come from the bracket schedule. Quality gates auto-proceed (WARN logged,
FAIL logged but pipeline continues). Writes _pipeline_params.json on completion.

Tune mode
---------
Same flow but every key knob is surfaced as a prompt before Stage 1, and all
quality gates stay active (normal quality histogram, storey confirmation, RANSAC
health, Voronoi toggle). Writes _pipeline_params.json so the sweet-spot values
can be reused.

Params mode
-----------
Loads a _pipeline_params.json from a previous tune run. Uses those exact values,
no prompts, no gates — fully deterministic replay.

At any interactive prompt, typing 'q' / selecting "Quit" aborts the pipeline.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

# Make sibling packages importable
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import questionary
from questionary import Style

from preprocessing import create_strategy, run_preprocessing
from preprocessing.cli import pick_input_file, pick_preprocessed_file, pick_run_folder
from preprocessing.config import PreprocessingConfig
from preprocessing.density_check import check_cloud_density
from preprocessing.evaluate import evaluate_normals
from ransac.run import detect_storeys_only, run_ransac_on_detected
from ransac.evaluate import evaluate_ransac
from segmentation.clustering import run_clustering, visualize_clustering_result
from segmentation.region_growing import run_room_segmentation
from segmentation.config import SegmentationConfig
from pipeline_ui import reporter


# ── Brand style ──────────────────────────────────────────────────────────────

BRAND_STYLE = Style([
    ("pointer",     "fg:#00E5CC bold blink"),
    ("highlighted", "fg:#00E5CC bold"),
    ("qmark",       "fg:#00E5CC bold"),
    ("answer",      "fg:#00E5CC bold"),
])


# ── Param save / load ─────────────────────────────────────────────────────────

_PARAM_KEYS = [
    "voxel_size", "mad_multiplier", "planarity_quantile",
    "kdtree_workers", "max_voxel_points", "region_growing_mode",
]

def _save_params(run_folders: list, params: dict):
    """Write _pipeline_params.json next to the first run folder."""
    if not run_folders:
        return
    out_dir = os.path.dirname(run_folders[0])
    path = os.path.join(out_dir, "_pipeline_params.json")
    with open(path, "w") as f:
        json.dump(params, f, indent=2)
    reporter.info(f"Params saved → {path}")


def _load_params(path: str) -> dict:
    """Load params from a JSON file. Raises if file not found or invalid."""
    if not os.path.isfile(path):
        print(f"\n  ERROR: params file not found: {path}")
        sys.exit(1)
    with open(path) as f:
        data = json.load(f)
    unknown = set(data) - set(_PARAM_KEYS)
    if unknown:
        print(f"  WARNING: unknown param keys ignored: {unknown}")
    return {k: data[k] for k in _PARAM_KEYS if k in data}


# ── Interactive helpers ───────────────────────────────────────────────────────

def prompt_choice(question: str, choices: list) -> str:
    """Arrow-key selection prompt. Returns chosen value; quits on 'quit'."""
    labels = [label for label, _ in choices]
    try:
        answer = questionary.select(
            question, choices=labels, style=BRAND_STYLE,
        ).ask()
    except KeyboardInterrupt:
        answer = None

    if answer is None:
        print("\nPipeline aborted by user.")
        sys.exit(0)

    value = dict(zip(labels, [v for _, v in choices]))[answer]
    if value == "quit":
        print("\nPipeline aborted by user.")
        sys.exit(0)
    return value


def _ask_float(label: str, default: float, lo: float, hi: float) -> float:
    """Prompt for a float override in tune mode. Enter = keep default."""
    while True:
        raw = questionary.text(
            f"{label} [{default}]  (range {lo}–{hi}, Enter to keep):",
            default="",
            style=BRAND_STYLE,
        ).ask()
        if raw is None:
            sys.exit(0)
        raw = raw.strip()
        if raw == "":
            return default
        try:
            v = float(raw)
            if lo <= v <= hi:
                return v
            print(f"    Must be between {lo} and {hi}.")
        except ValueError:
            print("    Enter a number.")


def prompt_tune_preprocessing(cfg: PreprocessingConfig, n_raw: int) -> dict:
    """Surface key preprocessing knobs in tune mode. Returns param dict."""
    from preprocessing.base import voxel_size_for_point_count

    bracket_voxel = voxel_size_for_point_count(n_raw)
    reporter.info(
        f"Bracket default for {n_raw:,} pts → voxel={bracket_voxel*1000:.1f}mm. "
        f"Override below or press Enter to accept."
    )

    voxel  = _ask_float("Voxel size (m)",         bracket_voxel, 0.010, 0.200)
    mad    = _ask_float("MAD multiplier",          cfg.mad_multiplier, 1.0, 6.0)
    planar = _ask_float("Planarity quantile",      cfg.planarity_quantile, 0.01, 0.40)

    return {"voxel_size": voxel, "mad_multiplier": mad,
            "planarity_quantile": planar}


# ── Stages ────────────────────────────────────────────────────────────────────

def stage_preprocessing(file_path: str, interactive: bool,
                        overrides: dict = None) -> str:
    """
    Run preprocessing + normal quality gate.
    Loops on FAIL only in interactive mode. Returns preprocessed .ply path.
    """
    overrides = overrides or {}

    while True:
        reporter.header("Stage 1/4 — Preprocessing")
        log_dir = os.path.dirname(file_path) or "."

        strategy = create_strategy(file_path)
        cfg = strategy.config

        # Apply param overrides (from tune prompt or loaded JSON)
        if "voxel_size" in overrides:
            cfg.voxel_size   = overrides["voxel_size"]
            cfg.adaptive_voxel = False          # user-specified: skip bracket
        if "mad_multiplier" in overrides:
            cfg.mad_multiplier = overrides["mad_multiplier"]
        if "planarity_quantile" in overrides:
            cfg.planarity_quantile = overrides["planarity_quantile"]
        if "kdtree_workers" in overrides:
            cfg.kdtree_workers = overrides["kdtree_workers"]
        if "max_voxel_points" in overrides:
            cfg.max_voxel_points = overrides["max_voxel_points"]

        if not check_cloud_density(file_path, cfg):
            sys.exit(1)

        with reporter.stage("Preprocessing", log_dir=log_dir):
            preprocessed_path = strategy.preprocess(file_path)

        if preprocessed_path is None:
            reporter.error("Preprocessing returned no output — aborting.")
            sys.exit(1)

        with reporter.stage("Normal quality check", log_dir=log_dir):
            result = evaluate_normals(preprocessed_path, source_path=file_path)
        grade = result["grade"]
        aligned_pct = result["aligned_frac"] * 100

        if grade == "PASS":
            return preprocessed_path

        if not interactive:
            reporter.warn(
                f"Normal quality: {grade} ({aligned_pct:.1f}% aligned) — "
                f"proceeding automatically (auto mode)."
            )
            return preprocessed_path

        choice = prompt_choice(
            f"Normal quality: {grade} ({aligned_pct:.1f}% aligned). What next?",
            [
                ("Re-run preprocessing",    "rerun"),
                ("Proceed to RANSAC anyway", "proceed"),
                ("Quit",                    "quit"),
            ],
        )
        if choice == "proceed":
            reporter.info(f"Proceeding despite {grade} grade.")
            return preprocessed_path
        # else: loop and re-run


def stage_ransac(preprocessed_path: str, interactive: bool):
    """
    Run storey detection + RANSAC. Confirms multi-storey split only in
    interactive mode.
    """
    reporter.header("Stage 2/4 — RANSAC")

    force_single = False
    log_dir = os.path.dirname(preprocessed_path)

    while True:
        with reporter.stage("Storey detection", log_dir=log_dir) as s:
            detection = detect_storeys_only(
                preprocessed_path, force_single=force_single,
            )
            n = len(detection["storeys"])
            s.bullet(
                f"{n} storey{'s' if n != 1 else ''} detected"
                + (" (forced single)" if force_single else "")
            )
            for st in detection["storeys"]:
                s.bullet(
                    f"Storey {st['storey_index']}: "
                    f"{len(st['pcd'].points):,} points"
                )

        if n > 1 and not force_single and interactive:
            choice = prompt_choice(
                f"Building detected as {n} storeys. Does this look correct?",
                [
                    ("Yes, looks correct — proceed",                 "proceed"),
                    ("No, single-storey was wrongly split — re-run", "rerun"),
                    ("Quit",                                          "quit"),
                ],
            )
            if choice == "rerun":
                reporter.info("Re-running detection with force_single_storey=True")
                force_single = True
                continue

        break

    n_storeys = len(detection["storeys"])
    with reporter.stage("RANSAC plane detection", log_dir=log_dir) as s:
        run_folders = run_ransac_on_detected(detection)

        if n_storeys > 1:
            from pipeline_ui import _UI_MARKER
            for i, folder in enumerate(run_folders, 1):
                s.bullet(f"[bold]Storey {i}[/bold]")
                wlog = os.path.join(folder, "_ransac_bullets.log")
                if os.path.isfile(wlog):
                    with open(wlog, encoding="utf-8", errors="replace") as f:
                        for line in f:
                            if line.startswith(_UI_MARKER):
                                payload = line[len(_UI_MARKER):].rstrip()
                                if payload:
                                    s.bullet(f"  {payload}")

    return run_folders


def _infer_base_name(run_folder: str) -> str:
    matches = glob.glob(os.path.join(run_folder, "*_floor.ply"))
    if matches:
        return os.path.basename(matches[0]).replace("_floor.ply", "")
    parent = os.path.basename(os.path.dirname(run_folder))
    grandparent = os.path.basename(
        os.path.dirname(os.path.dirname(run_folder))
    )
    if parent.lower().startswith("storey_"):
        idx = parent.split("_")[-1]
        return f"{grandparent}_storey_{idx}"
    return grandparent


def _resolve_run_folders(picked: str) -> list:
    if glob.glob(os.path.join(picked, "*_floor.ply")):
        return [picked]

    storey_dirs = sorted(glob.glob(os.path.join(picked, "Storey_*")))
    if storey_dirs:
        folders = []
        for s in storey_dirs:
            runs = sorted(glob.glob(os.path.join(s, "Run_*")))
            runs = [r for r in runs if glob.glob(os.path.join(r, "*_floor.ply"))]
            if runs:
                folders.append(runs[-1])
        if folders:
            return folders

    runs = sorted(glob.glob(os.path.join(picked, "Run_*")))
    runs = [r for r in runs if glob.glob(os.path.join(r, "*_floor.ply"))]
    if runs:
        return [runs[-1]]

    print(f"\n  ERROR: No run folder with *_floor.ply found under:\n    {picked}")
    sys.exit(1)


def stage_clustering(run_folders: list, interactive: bool) -> list:
    """
    RANSAC health check + DBSCAN clustering. In auto/params mode, WARN/FAIL
    grades are logged but the pipeline proceeds automatically.
    """
    reporter.header("Stage 3/4 — DBSCAN Clustering")

    passed_folders = []
    multi = len(run_folders) > 1

    for idx, run_folder in enumerate(run_folders, 1):
        base_name = _infer_base_name(run_folder)
        result = evaluate_ransac(run_folder, base_name)
        grade = result["grade"]

        if grade == "SKIP":
            reporter.warn(f"{base_name}: cannot evaluate — skipping health check")
        elif grade != "PASS":
            if interactive:
                choice = prompt_choice(
                    f"RANSAC health: {grade} ({base_name}). How do you want to proceed?",
                    [
                        ("Proceed to Clustering",                         "proceed"),
                        ("Skip this storey — continue with the rest",     "skip"),
                        ("Stop here — inspect outputs before continuing", "stop"),
                        ("Quit",                                          "quit"),
                    ],
                )
                if choice == "skip":
                    reporter.info(f"Skipping {base_name}")
                    continue
                if choice == "stop":
                    reporter.warn("Stopping before clustering.")
                    reporter.info(f"Inspect: {run_folder}")
                    return None
            else:
                reporter.warn(
                    f"RANSAC health: {grade} ({base_name}) — "
                    f"proceeding automatically (auto/params mode)."
                )

        stage_label = f"Clustering: Storey {idx}" if multi else "Clustering"
        try:
            with reporter.stage(stage_label, log_dir=run_folder):
                run_clustering(run_folder, base_name, visualize=False)
            passed_folders.append(run_folder)

            if interactive:
                reporter.info(
                    f"Opening clustering inspection windows for {base_name} "
                    f"(close each to continue)"
                )
                try:
                    visualize_clustering_result(run_folder, base_name)
                except Exception as ve:
                    reporter.warn(f"Could not open visualization: {ve}")
        except Exception as e:
            reporter.error(f"Clustering failed for {base_name}: {e}")
            if not interactive:
                reporter.warn("Skipping failed storey (auto/params mode).")
                continue
            if multi:
                choice = prompt_choice(
                    "Clustering failed for this storey. What next?",
                    [
                        ("Skip this storey — continue with the rest", "skip"),
                        ("Stop the pipeline",                         "stop"),
                        ("Quit",                                      "quit"),
                    ],
                )
                if choice == "skip":
                    continue
                return None
            return None

    if not passed_folders:
        print("\n  All storeys were skipped — nothing to proceed with.")
        return None

    return passed_folders


def _open_image(path: str):
    try:
        if sys.platform == "win32" or "microsoft" in os.uname().release.lower():
            if path.startswith("/mnt/"):
                drive = path[5]
                win_path = f"{drive.upper()}:\\{path[7:].replace('/', '\\')}"
            else:
                win_path = path
            subprocess.Popen(
                ["cmd.exe", "/c", "start", "", win_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:
        print(f"  Could not open image viewer: {e}")
        print(f"  View manually: {path}")


_MODE_LABELS = {
    "watershed":      "Watershed",
    "bottleneck_on":  "Bottleneck + Voronoi ON",
    "bottleneck_off": "Bottleneck + Voronoi OFF",
}


def _config_for_mode(mode: str) -> SegmentationConfig:
    if mode == "watershed":
        return SegmentationConfig(
            room_split_mode="watershed",
            bottleneck_enabled=False,
            voronoi_enabled=False,
        )
    if mode == "bottleneck_on":
        return SegmentationConfig(
            room_split_mode="bottleneck",
            bottleneck_enabled=True,
            voronoi_enabled=True,
        )
    if mode == "bottleneck_off":
        return SegmentationConfig(
            room_split_mode="bottleneck",
            bottleneck_enabled=True,
            voronoi_enabled=False,
        )
    raise ValueError(f"Unknown mode: {mode}")


def stage_region_growing(run_folders: list, interactive: bool,
                         default_mode: str = "bottleneck_off") -> list:
    """
    Region growing with per-storey review loop in interactive mode.
    In auto/params mode, runs once with default_mode and moves on.
    """
    reporter.header("Stage 4/4 — Region Growing")

    multi = len(run_folders) > 1
    for idx, run_folder in enumerate(run_folders, 1):
        base_name = _infer_base_name(run_folder)

        if not interactive:
            config = _config_for_mode(default_mode)
            mode_label = _MODE_LABELS[default_mode]
            stage_label = (f"Region Growing: Storey {idx} — {mode_label}"
                           if multi else f"Region Growing — {mode_label}")
            with reporter.stage(stage_label, log_dir=run_folder):
                run_room_segmentation(run_folder, base_name, config=config)
            continue

        # Tune / interactive path — full review loop
        default_cfg = SegmentationConfig()
        if default_cfg.room_split_mode == "watershed":
            mode = "watershed"
        elif default_cfg.voronoi_enabled:
            mode = "bottleneck_on"
        else:
            mode = "bottleneck_off"

        viewer_path = None
        while True:
            config = _config_for_mode(mode)
            mode_label = _MODE_LABELS[mode]
            stage_label = (f"Region Growing: Storey {idx} — {mode_label}"
                           if multi else f"Region Growing — {mode_label}")
            with reporter.stage(stage_label, log_dir=run_folder):
                result = run_room_segmentation(run_folder, base_name, config=config)

            if viewer_path and os.path.isfile(viewer_path):
                try:
                    os.remove(viewer_path)
                except OSError:
                    pass
                viewer_path = None

            map_path = result.get("map_path")
            if map_path and os.path.isfile(map_path):
                stem, ext = os.path.splitext(map_path)
                stamp = time.strftime("%H%M%S")
                viewer_path = f"{stem}__preview_{mode}_{stamp}{ext}"
                shutil.copy2(map_path, viewer_path)
                reporter.info(f"Opening room map: {os.path.basename(map_path)}")
                _open_image(viewer_path)

            n_rooms = result["n_rooms"]
            total_area = result["total_area_m2"]
            choice = prompt_choice(
                f"Region Growing ({mode_label}): "
                f"{n_rooms} room(s), {total_area:.1f} m2 total. "
                f"Satisfied with the result?",
                [
                    ("Yes — accept and continue",                    "accept"),
                    (f"Re-run: {_MODE_LABELS['watershed']}",         "watershed"),
                    (f"Re-run: {_MODE_LABELS['bottleneck_on']}",     "bottleneck_on"),
                    (f"Re-run: {_MODE_LABELS['bottleneck_off']}",    "bottleneck_off"),
                    ("Quit",                                         "quit"),
                ],
            )
            if choice == "accept":
                # Remember which mode the user settled on
                default_mode = mode
                break
            mode = choice

        if viewer_path and os.path.isfile(viewer_path):
            try:
                os.remove(viewer_path)
            except OSError:
                pass

    return run_folders, default_mode


# ── Entry point ───────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="3D Geodata Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Modes:\n"
            "  (default)        Auto — bracket defaults, no prompts\n"
            "  --tune           Interactive — prompt knobs + all quality gates\n"
            "  --params FILE    Replay — load saved params, no prompts\n"
        ),
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--tune",   action="store_true",
                       help="Interactive tuning mode")
    group.add_argument("--params", metavar="FILE",
                       help="Load params from a _pipeline_params.json")
    return p.parse_args()


def main():
    args = _parse_args()

    # Determine mode
    if args.tune:
        mode_label = "TUNE"
        interactive = True
        overrides = {}
    elif args.params:
        mode_label = "PARAMS"
        interactive = False
        overrides = _load_params(args.params)
        reporter.info(f"Loaded params from {args.params}: {overrides}")
    else:
        mode_label = "AUTO"
        interactive = False
        overrides = {}

    reporter.banner()
    reporter.info(f"Mode: {mode_label}")

    entry = prompt_choice(
        "Where would you like to start?",
        [
            ("Start from Preprocessing (raw cloud)",                 "preprocess"),
            ("Continue from RANSAC (already-preprocessed .ply)",     "ransac"),
            ("Continue from Region Growing (existing run folder)",   "region"),
            ("Quit",                                                  "quit"),
        ],
    )

    raw_file_path = None
    preprocessed_path = None

    if entry == "preprocess":
        raw_file_path = pick_input_file()
        print(f"  Input: {raw_file_path}")

        # In tune mode, count raw points and prompt for knob overrides
        if interactive:
            import open3d as o3d
            import numpy as np
            tmp = o3d.io.read_point_cloud(raw_file_path)
            n_raw = len(tmp.points)
            del tmp
            cfg_tmp = create_strategy(raw_file_path).config
            overrides = prompt_tune_preprocessing(cfg_tmp, n_raw)

        preprocessed_path = stage_preprocessing(
            raw_file_path, interactive=interactive, overrides=overrides,
        )
        run_folders = stage_ransac(preprocessed_path, interactive=interactive)
        run_folders = stage_clustering(run_folders, interactive=interactive)
        if run_folders is None:
            print("\n  Pipeline stopped — no storeys to process.")
            return

    elif entry == "ransac":
        preprocessed_path = pick_preprocessed_file()
        print(f"  Preprocessed input: {preprocessed_path}")
        run_folders = stage_ransac(preprocessed_path, interactive=interactive)
        run_folders = stage_clustering(run_folders, interactive=interactive)
        if run_folders is None:
            print("\n  Pipeline stopped — no storeys to process.")
            return

    else:  # "region"
        picked = pick_run_folder()
        print(f"  Picked folder: {picked}")
        run_folders = _resolve_run_folders(picked)
        print(f"  Resolved {len(run_folders)} run folder(s):")
        for f in run_folders:
            print(f"    → {f}")

    default_rg_mode = overrides.get("region_growing_mode", "watershed")
    run_folders, final_rg_mode = stage_region_growing(
        run_folders, interactive=interactive, default_mode=default_rg_mode,
    )

    # Collect final params and save
    final_params = {
        "voxel_size":          overrides.get("voxel_size", None),
        "mad_multiplier":      overrides.get("mad_multiplier", 3.0),
        "planarity_quantile":  overrides.get("planarity_quantile", 0.10),
        "kdtree_workers":      overrides.get("kdtree_workers", -1),
        "max_voxel_points":    overrides.get("max_voxel_points", 4_000_000),
        "region_growing_mode": final_rg_mode,
    }
    _save_params(run_folders, final_params)

    print("\n" + "=" * 65)
    print(f"  PIPELINE COMPLETE  [{mode_label}]")
    print("=" * 65)
    if raw_file_path is not None:
        print(f"  Input:         {raw_file_path}")
    if preprocessed_path is not None:
        print(f"  Preprocessed:  {preprocessed_path}")
    print(f"  Run folders:")
    for folder in run_folders:
        print(f"    → {folder}")
    if final_params.get("voxel_size"):
        print(f"  Voxel used:    {final_params['voxel_size']*1000:.1f}mm")
    print(f"  Region mode:   {final_params['region_growing_mode']}")


if __name__ == "__main__":
    main()
