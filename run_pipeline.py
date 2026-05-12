"""
3D Geodata Pipeline — Preprocessing → RANSAC → Clustering → Region Growing.

Usage
-----
    python run_pipeline.py                      # auto: bracket defaults, no prompts
    python run_pipeline.py --tune               # tune: prompt for knobs + all gates on
    python run_pipeline.py --params params.json # params: load saved knobs, no prompts

    # Headless service mode (skips file picker + entry prompt; for backend integration)
    python run_pipeline.py --input PATH --start-from {preprocess,ransac,region}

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

Headless / service mode
-----------------------
``--input`` and ``--start-from`` together bypass the file picker and the
"where to start" prompt. Combine with ``--params`` (or leave it off for auto
defaults) to make the pipeline fully callable by ``pipeline_service.py`` or
any backend processing service. ``--tune`` is incompatible — tuning is
interactive by design.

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
from pipeline_paths import (
    RunPaths,
    is_new_layout,
    merge_rooms_json,
    stage_dir,
)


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

def _save_params(paths: "RunPaths | None", run_folders: list, params: dict):
    """Write _pipeline_params.json into the run folder (new layout) or
    next to the first storey run folder (legacy)."""
    if paths is not None:
        path = paths.params_json
        os.makedirs(os.path.dirname(path), exist_ok=True)
    elif run_folders:
        # Legacy fallback: write one level above the first storey run folder.
        path = os.path.join(os.path.dirname(run_folders[0]),
                            "_pipeline_params.json")
    else:
        return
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
                        overrides: dict = None,
                        paths: "RunPaths | None" = None) -> str:
    """
    Run preprocessing + normal quality gate.
    Loops on FAIL only in interactive mode. Returns preprocessed .ply path.
    """
    overrides = overrides or {}

    # Stage logs and the preprocessed .ply land under ``paths.logs_dir`` /
    # ``paths.preprocessed_ply`` when ``paths`` is supplied; otherwise they
    # fall back to the legacy "next to the raw input" behaviour.
    if paths is not None:
        paths.ensure_run_skeleton()
        log_dir = paths.logs_dir
        preprocessed_target = paths.preprocessed_ply
    else:
        log_dir = os.path.dirname(file_path) or "."
        preprocessed_target = None

    while True:
        reporter.header("Stage 1/4 — Preprocessing")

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

        if not check_cloud_density(file_path, cfg, interactive=interactive):
            sys.exit(1)

        with reporter.stage("Preprocessing", log_dir=log_dir):
            preprocessed_path = strategy.preprocess(
                file_path, output_path=preprocessed_target)

        if preprocessed_path is None:
            reporter.error("Preprocessing returned no output — aborting.")
            sys.exit(1)

        with reporter.stage("Normal quality check", log_dir=log_dir):
            result = evaluate_normals(preprocessed_path, source_path=file_path, interactive=interactive)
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


def stage_ransac(preprocessed_path: str, interactive: bool,
                 paths: "RunPaths | None" = None):
    """
    Run storey detection + RANSAC. Confirms multi-storey split only in
    interactive mode.
    """
    reporter.header("Stage 2/4 — RANSAC")

    force_single = False
    if paths is not None:
        paths.ensure_run_skeleton()
        log_dir = paths.logs_dir
    else:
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
        run_folders = run_ransac_on_detected(detection, paths=paths)

        if n_storeys > 1:
            from pipeline_ui import _UI_MARKER
            from pipeline_paths import logs_dir as _logs_dir
            for i, folder in enumerate(run_folders, 1):
                s.bullet(f"[bold]Storey {i}[/bold]")
                # New layout: storey logs live in <storey>/logs/.
                # Legacy layout: log sits flat in run folder.
                wlog = os.path.join(_logs_dir(folder, create=False),
                                    "_ransac_bullets.log")
                if not os.path.isfile(wlog):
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
    """Derive the filename prefix for a storey-rooted run folder.

    Works for both new (``<run>/stages/ransac/<base>_floor.ply``) and
    legacy (``<run>/<base>_floor.ply``) layouts.
    """
    # New layout: ransac dir has the floor.ply
    new_match = glob.glob(os.path.join(
        run_folder, "stages", "ransac", "*_floor.ply"))
    if new_match:
        return os.path.basename(new_match[0]).replace("_floor.ply", "")
    # Legacy layout: floor.ply sits flat in the run folder
    legacy_match = glob.glob(os.path.join(run_folder, "*_floor.ply"))
    if legacy_match:
        return os.path.basename(legacy_match[0]).replace("_floor.ply", "")
    # Last-resort name inference from the folder path itself
    parent = os.path.basename(os.path.dirname(run_folder))
    grandparent = os.path.basename(
        os.path.dirname(os.path.dirname(run_folder))
    )
    if parent.lower().startswith("storey_"):
        idx = parent.split("_")[-1]
        return f"{grandparent}_storey_{idx}"
    return grandparent


def _has_ransac_outputs(folder: str) -> bool:
    """``True`` if ``folder`` is a storey-rooted run folder with RANSAC outputs."""
    return bool(
        glob.glob(os.path.join(folder, "stages", "ransac", "*_floor.ply"))
        or glob.glob(os.path.join(folder, "*_floor.ply"))
    )


def _resolve_run_folders(picked: str) -> list:
    """Resolve a user-picked path into a list of storey-rooted run folders.

    Accepts (in order of preference):
    1. A new-layout storey-rooted folder (has ``stages/ransac/*_floor.ply``)
    2. A new-layout multi-storey run folder (has ``storey_*`` subdirs)
    3. A new-layout run folder with single-storey RANSAC outputs
    4. A scan root containing ``run_<ts>/`` folders → take the latest
    5. A legacy run folder with flat ``*_floor.ply``
    6. A legacy scan parent with ``Storey_*/Run_<ts>/`` (multi-storey)
    7. A legacy scan parent with ``Run_<ts>/`` folders → take the latest
    """
    # 1 + 5: storey-rooted folder (new or legacy)
    if _has_ransac_outputs(picked):
        return [picked]

    # 2: new-layout multi-storey run folder
    new_storey_dirs = sorted(glob.glob(os.path.join(picked, "storey_*")))
    new_storey_dirs = [s for s in new_storey_dirs if _has_ransac_outputs(s)]
    if new_storey_dirs:
        return new_storey_dirs

    # 4: scan root with ``run_<ts>/`` folders (new layout)
    new_runs = sorted(glob.glob(os.path.join(picked, "run_*")))
    new_runs = [r for r in new_runs if os.path.isdir(r)]
    if new_runs:
        latest = new_runs[-1]
        # Recurse one level: latest run folder may itself be multi-storey
        if _has_ransac_outputs(latest):
            return [latest]
        sub_storey = sorted(glob.glob(os.path.join(latest, "storey_*")))
        sub_storey = [s for s in sub_storey if _has_ransac_outputs(s)]
        if sub_storey:
            return sub_storey

    # 6: legacy multi-storey
    legacy_storey_dirs = sorted(glob.glob(os.path.join(picked, "Storey_*")))
    if legacy_storey_dirs:
        folders = []
        for s in legacy_storey_dirs:
            runs = sorted(glob.glob(os.path.join(s, "Run_*")))
            runs = [r for r in runs if _has_ransac_outputs(r)]
            if runs:
                folders.append(runs[-1])
        if folders:
            return folders

    # 7: legacy single-storey under scan parent
    legacy_runs = sorted(glob.glob(os.path.join(picked, "Run_*")))
    legacy_runs = [r for r in legacy_runs if _has_ransac_outputs(r)]
    if legacy_runs:
        return [legacy_runs[-1]]

    print(f"\n  ERROR: No run folder with RANSAC outputs found under:\n    {picked}")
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
        result = evaluate_ransac(run_folder, base_name, interactive=interactive)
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
        # New layout: per-storey log lives in <storey>/logs/. Legacy layout:
        # log writes flat into the run folder. ``logs_dir`` resolves both.
        from pipeline_paths import logs_dir as _logs_dir
        log_dir = _logs_dir(run_folder)
        try:
            with reporter.stage(stage_label, log_dir=log_dir):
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
                         default_mode: str = "bottleneck_off",
                         paths: "RunPaths | None" = None) -> list:
    """
    Region growing with per-storey review loop in interactive mode.
    In auto/params mode, runs once with default_mode and moves on.
    """
    reporter.header("Stage 4/4 — Region Growing")

    # Region-growing logs are cross-storey in the new layout (one combined
    # log under <run>/logs/region_growing.log). Fallback: the per-storey
    # run folder for legacy layouts that didn't have a shared log dir.
    from pipeline_paths import logs_dir as _logs_dir
    if paths is not None and paths.layout == "new":
        rg_log_dir = paths.logs_dir
        os.makedirs(rg_log_dir, exist_ok=True)
    else:
        rg_log_dir = None  # signal "use per-storey log dir"

    multi = len(run_folders) > 1
    for idx, run_folder in enumerate(run_folders, 1):
        base_name = _infer_base_name(run_folder)
        log_dir = rg_log_dir if rg_log_dir is not None else _logs_dir(run_folder)

        if not interactive:
            config = _config_for_mode(default_mode)
            mode_label = _MODE_LABELS[default_mode]
            stage_label = (f"Region Growing: Storey {idx} — {mode_label}"
                           if multi else f"Region Growing — {mode_label}")
            with reporter.stage(stage_label, log_dir=log_dir):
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
            with reporter.stage(stage_label, log_dir=log_dir):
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


# ── Result publishing (cross-storey JSON merge + run timestamp marker) ───────

def _publish_results(paths: "RunPaths", run_folders: list) -> None:
    """Merge per-storey rooms.json into one platform-facing file in result/.

    Per-storey region-growing produces ``stages/region_growing/<base>_rooms.json``
    files; this function gathers them, calls ``merge_rooms_json``, and writes
    a single ``<root>/result/<base>_rooms.json``. It also stamps a
    ``.run_timestamp`` marker so re-runs are traceable even though
    ``result/`` is overwritten each time.
    """
    paths.ensure_result_dir()
    paths.write_run_timestamp_marker()

    from pipeline_paths import stage_dir as _stage_dir, is_new_layout as _is_new_layout
    per_storey = []
    for folder in run_folders:
        base = _infer_base_name(folder)
        # New layout: each storey run folder has its own stages/region_growing/.
        # Legacy: JSON sits flat in the run folder.
        if _is_new_layout(folder):
            rg_dir = _stage_dir(folder, "region_growing", create=False)
        else:
            rg_dir = folder
        candidates = [
            os.path.join(rg_dir, f"{base}_rooms.json"),
            os.path.join(folder, f"{base}_rooms.json"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                per_storey.append(c)
                break

    if not per_storey:
        reporter.warn("No per-storey rooms.json files found — skipping merge.")
        return

    merged = merge_rooms_json(
        per_storey,
        scan_name=paths.base,
        run_timestamp=paths.run_timestamp,
        output_path=paths.merged_rooms_json,
    )
    reporter.success(
        f"Published → {paths.merged_rooms_json}  "
        f"({merged['n_storeys']} storey{'s' if merged['n_storeys'] != 1 else ''}, "
        f"{merged['total_rooms']} room{'s' if merged['total_rooms'] != 1 else ''}, "
        f"{merged['total_area_m2']:.1f} m²)"
    )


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
            "\n"
            "Headless (service) mode:\n"
            "  --input PATH --start-from STAGE\n"
            "                   Skip file picker + entry prompt. STAGE is one of\n"
            "                   preprocess | ransac | region. For 'preprocess' PATH\n"
            "                   is a raw scan; for 'ransac' a *_preprocessed.ply;\n"
            "                   for 'region' an existing run folder. Combine with\n"
            "                   --params for deterministic replay. Incompatible\n"
            "                   with --tune.\n"
        ),
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--tune",   action="store_true",
                       help="Interactive tuning mode")
    group.add_argument("--params", metavar="FILE",
                       help="Load params from a _pipeline_params.json")
    p.add_argument("--input", metavar="PATH",
                   help="Headless mode: path to raw scan, preprocessed PLY, "
                        "or existing run folder. Requires --start-from.")
    p.add_argument("--start-from", dest="start_from",
                   choices=("preprocess", "ransac", "region"),
                   help="Headless mode: pipeline entry point. Requires --input.")
    return p.parse_args()


def _validate_headless_input(path: str, start_from: str) -> None:
    """Validate that --input matches the shape required by --start-from.

    Aborts with exit code 2 (CLI usage error) on mismatch — same convention
    argparse uses, so a service can distinguish bad-request from pipeline
    failure (exit code 1) via the exit code alone.
    """
    if start_from == "region":
        if not os.path.isdir(path):
            print(f"\n  ERROR: --start-from region expects a directory, got: {path}")
            sys.exit(2)
    else:
        if not os.path.isfile(path):
            print(f"\n  ERROR: --input file not found: {path}")
            sys.exit(2)
        if start_from == "ransac" and not path.lower().endswith(".ply"):
            print(f"\n  ERROR: --start-from ransac expects a .ply file, got: {path}")
            sys.exit(2)


def main():
    args = _parse_args()

    # ── Headless / service mode validation ─────────────────────────────
    # --input and --start-from must come together; neither alone makes sense.
    if bool(args.input) ^ bool(args.start_from):
        print("\n  ERROR: --input and --start-from must be specified together.")
        sys.exit(2)
    headless = bool(args.input)
    if headless and args.tune:
        print("\n  ERROR: --tune cannot be combined with --input/--start-from "
              "(tuning is interactive by design).")
        sys.exit(2)
    if headless:
        _validate_headless_input(args.input, args.start_from)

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
    reporter.info(f"Mode: {mode_label}{' (headless)' if headless else ''}")

    if headless:
        entry = args.start_from
        reporter.info(f"Headless entry: {entry} → {args.input}")
    else:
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
    paths: "RunPaths | None" = None

    if entry == "preprocess":
        raw_file_path = args.input if headless else pick_input_file()
        print(f"  Input: {raw_file_path}")

        # Build the run-paths bundle up front so all stages share one
        # timestamp + one new-layout run folder.
        paths = RunPaths.for_new_run(raw_file_path)
        paths.ensure_run_skeleton()
        reporter.info(f"Run folder: {paths.run_dir}")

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
            paths=paths,
        )
        run_folders = stage_ransac(
            preprocessed_path, interactive=interactive, paths=paths)
        run_folders = stage_clustering(run_folders, interactive=interactive)
        if run_folders is None:
            print("\n  Pipeline stopped — no storeys to process.")
            return

    elif entry == "ransac":
        preprocessed_path = args.input if headless else pick_preprocessed_file()
        print(f"  Preprocessed input: {preprocessed_path}")

        paths = RunPaths.for_new_run(preprocessed_path)
        paths.ensure_run_skeleton()
        reporter.info(f"Run folder: {paths.run_dir}")

        # If the preprocessed.ply isn't already at paths.preprocessed_ply,
        # copy it so the new run folder is self-contained.
        if os.path.abspath(preprocessed_path) != os.path.abspath(paths.preprocessed_ply):
            os.makedirs(os.path.dirname(paths.preprocessed_ply), exist_ok=True)
            shutil.copy2(preprocessed_path, paths.preprocessed_ply)
            preprocessed_path = paths.preprocessed_ply

        run_folders = stage_ransac(
            preprocessed_path, interactive=interactive, paths=paths)
        run_folders = stage_clustering(run_folders, interactive=interactive)
        if run_folders is None:
            print("\n  Pipeline stopped — no storeys to process.")
            return

    else:  # "region"
        picked = args.input if headless else pick_run_folder()
        print(f"  Picked folder: {picked}")
        run_folders = _resolve_run_folders(picked)
        print(f"  Resolved {len(run_folders)} run folder(s):")
        for f in run_folders:
            print(f"    → {f}")
        # When resuming from existing run folders, ``paths`` stays None and
        # the merged-JSON / params writers fall back to the legacy
        # behaviour (one level above the first storey run folder).

    default_rg_mode = overrides.get("region_growing_mode", "watershed")
    run_folders, final_rg_mode = stage_region_growing(
        run_folders, interactive=interactive, default_mode=default_rg_mode,
        paths=paths,
    )

    # Publish the platform-facing rooms.json — one merged file across all
    # storeys, written into <root>/result/. For new runs we merge from the
    # per-storey JSON scratch paths under stages/region_growing/.
    if paths is not None:
        _publish_results(paths, run_folders)

    # Collect final params and save
    final_params = {
        "voxel_size":          overrides.get("voxel_size", None),
        "mad_multiplier":      overrides.get("mad_multiplier", 3.0),
        "planarity_quantile":  overrides.get("planarity_quantile", 0.10),
        "kdtree_workers":      overrides.get("kdtree_workers", -1),
        "max_voxel_points":    overrides.get("max_voxel_points", 4_000_000),
        "region_growing_mode": final_rg_mode,
    }
    _save_params(paths, run_folders, final_params)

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
