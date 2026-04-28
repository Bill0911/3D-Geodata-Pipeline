"""
3D Geodata Pipeline — Preprocessing → RANSAC → Clustering → Region Growing.

Usage
-----
    python run_pipeline.py

A file picker dialog opens automatically — select your raw .lcc / .ply / .las / .laz file.

Flow
----
1. Preprocessing runs on the raw cloud.
2. Normal Quality Evaluator grades the preprocessed output.
   - FAIL: user is prompted to re-run or proceed.
   - PASS / WARN: automatically proceeds.
3. Storey detection runs on the preprocessed cloud.
   - If multiple storeys detected, user is asked whether the split looks wrong.
4. RANSAC runs on the (possibly corrected) storeys.
5. RANSAC Health Check grades the segmentation output.
   - FAIL / WARN: user is prompted to proceed or stop for manual inspection.
   - PASS: automatically proceeds to clustering.
6. DBSCAN Clustering runs on each run folder (no copy-paste needed).
7. Region Growing runs on each run folder (room segmentation + area calculation).

At any prompt, typing 'q' / selecting "Quit" aborts the entire pipeline.
"""

import glob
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
from preprocessing.density_check import check_cloud_density
from preprocessing.evaluate import evaluate_normals
from ransac.run import detect_storeys_only, run_ransac_on_detected
from ransac.evaluate import evaluate_ransac
from segmentation.clustering import run_clustering, visualize_clustering_result
from segmentation.region_growing import run_room_segmentation
from segmentation.config import SegmentationConfig
from pipeline_ui import reporter


# Brand-styled questionary prompts: teal `»` pointer + highlighted choice.
# `blink` is the closest prompt_toolkit gets to animation (real color cycling
# would need a background thread, which questionary's blocking loop forbids).
BRAND_STYLE = Style([
    ("pointer",     "fg:#00E5CC bold blink"),
    ("highlighted", "fg:#00E5CC bold"),
    ("qmark",       "fg:#00E5CC bold"),
    ("answer",      "fg:#00E5CC bold"),
])


def prompt_choice(question: str, choices: list) -> str:
    """
    Show an interactive arrow-key selection prompt.

    `choices` is a list of (label, value) tuples. The selected value is
    returned. If the user picks "quit", the pipeline aborts immediately.
    A KeyboardInterrupt (Ctrl+C) also aborts cleanly.
    """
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


def stage_preprocessing(file_path: str) -> str:
    """
    Run preprocessing + normal quality gate.
    Loops on FAIL if user chooses to re-run. Returns preprocessed .ply path.
    """
    while True:
        reporter.header("Stage 1/4 — Preprocessing")
        log_dir = os.path.dirname(file_path) or "."

        # Density check runs OUTSIDE the reporter stage because it may
        # prompt the user (input()) when the cloud is over-dense.
        strategy = create_strategy(file_path)
        if not check_cloud_density(file_path, strategy.config):
            sys.exit(1)

        # Actual preprocessing — non-interactive, wrapped so the bullets
        # render under the live spinner just like Stages 2/3/4.
        with reporter.stage("Preprocessing", log_dir=log_dir):
            preprocessed_path = strategy.preprocess(file_path)

        if preprocessed_path is None:
            reporter.error("Preprocessing returned no output — aborting.")
            sys.exit(1)

        # Normal quality evaluation — also non-interactive (the histogram
        # plt.show() only fires for WARN/FAIL, after the stage has finalised).
        with reporter.stage("Normal quality check", log_dir=log_dir):
            result = evaluate_normals(preprocessed_path, source_path=file_path)
        grade = result["grade"]

        if grade == "PASS":
            return preprocessed_path

        aligned_pct = result["aligned_frac"] * 100
        choice = prompt_choice(
            f"Normal quality: {grade} ({aligned_pct:.1f}% aligned). What next?",
            [
                ("Re-run preprocessing",          "rerun"),
                ("Proceed to RANSAC anyway",       "proceed"),
                ("Quit",                           "quit"),
            ],
        )
        if choice == "proceed":
            reporter.info(f"Proceeding despite {grade} grade.")
            return preprocessed_path
        # else: "rerun" → loop and re-run preprocessing


def stage_ransac(preprocessed_path: str):
    """
    Run storey detection, confirm with user if multi-storey looks wrong,
    then run RANSAC on the detected storeys.
    """
    reporter.header("Stage 2/4 — RANSAC")

    force_single = False
    detection = None
    # Put the log next to the preprocessed file so it's easy to find.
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

        if n > 1 and not force_single:
            choice = prompt_choice(
                f"Building detected as {n} storeys. Does this look correct?",
                [
                    ("Yes, looks correct — proceed",                          "proceed"),
                    ("No, single-storey was wrongly split — re-run",          "rerun"),
                    ("Quit",                                                   "quit"),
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

        # Single-storey RANSAC ran in the main process, so its _ui() marker
        # lines were already surfaced live by the reporter's marker tap.
        # Multi-storey RANSAC ran in parallel workers whose stdout was
        # redirected to per-worker log files — replay the markers now,
        # grouped by storey, so the user sees the same structure.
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
    """
    Derive base_name from a run folder by looking for *_floor.ply.
    Falls back to the grandparent directory name for multi-storey layouts.
    """
    matches = glob.glob(os.path.join(run_folder, "*_floor.ply"))
    if matches:
        return os.path.basename(matches[0]).replace("_floor.ply", "")
    # Multi-storey layout: .../BaseName/Storey_1/Run_timestamp → "BaseName_storey_1"
    parent = os.path.basename(os.path.dirname(run_folder))   # e.g. "Storey_1"
    grandparent = os.path.basename(
        os.path.dirname(os.path.dirname(run_folder))          # e.g. "map_lidar"
    )
    if parent.lower().startswith("storey_"):
        idx = parent.split("_")[-1]
        return f"{grandparent}_storey_{idx}"
    return grandparent


def _resolve_run_folders(picked: str) -> list:
    """
    Turn a user-picked directory into a list of run folders ready for
    Stage 4 (Region Growing).

    Accepts any of:
      - a run folder itself (contains *_floor.ply) → [picked]
      - a single-storey scan folder (contains Run_*/..._floor.ply) → latest Run_*
      - a multi-storey scan folder (contains Storey_*/Run_*/...) → latest Run_* per storey
    """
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


def stage_clustering(run_folders: list) -> list:
    """
    Run RANSAC health check then DBSCAN clustering on each run folder.

    For each folder:
      - Evaluates RANSAC output quality (point counts, height_range, wall planes).
      - On PASS: proceeds automatically.
      - On WARN / FAIL: shows health chart and prompts the user.
        User can proceed, skip this storey, stop entirely, or quit.
      - Calls run_clustering(run_folder, base_name, visualize=True).

    Returns the list of run_folders that were successfully clustered.
    Returns None only if the user chose to stop entirely.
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
                reporter.info(f"Inspect the outputs in: {run_folder}")
                reporter.info("Then run clustering manually: "
                              "python segmentation/clustering.py")
                return None

        stage_label = (f"Clustering: Storey {idx}"
                       if multi else "Clustering")
        try:
            with reporter.stage(stage_label, log_dir=run_folder):
                run_clustering(run_folder, base_name, visualize=False)
            passed_folders.append(run_folder)
            # Open3D windows are blocking — show them *after* the reporter
            # stage has finalized so the spinner doesn't sit open waiting
            # for the user to close each window.
            reporter.info(f"Opening clustering inspection windows for {base_name} "
                          f"(close each to continue)")
            try:
                visualize_clustering_result(run_folder, base_name)
            except Exception as ve:
                reporter.warn(f"Could not open visualization: {ve}")
        except Exception as e:
            reporter.error(f"Clustering failed for {base_name}: {e}")
            if len(run_folders) > 1:
                choice = prompt_choice(
                    "Clustering failed for this storey. What next?",
                    [
                        ("Skip this storey — continue with the rest", "skip"),
                        ("Stop the pipeline",                         "stop"),
                        ("Quit",                                      "quit"),
                    ],
                )
                if choice == "skip":
                    print(f"  Skipping {base_name}.")
                    continue
                return None
            else:
                print("  Single-storey pipeline — cannot skip.")
                return None

    if not passed_folders:
        print("\n  All storeys were skipped — nothing to proceed with.")
        return None

    return passed_folders


def _open_image(path: str):
    """Open an image file with the OS default viewer (non-blocking)."""
    try:
        if sys.platform == "win32" or "microsoft" in os.uname().release.lower():
            # Windows or WSL — use Windows start command
            # Convert WSL paths to Windows paths if needed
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
    "watershed":     "Watershed",
    "bottleneck_on": "Bottleneck + Voronoi ON",
    "bottleneck_off": "Bottleneck + Voronoi OFF",
}


def _config_for_mode(mode: str) -> SegmentationConfig:
    """Build a SegmentationConfig for one of the three comparison modes."""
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


def stage_region_growing(run_folders: list) -> list:
    """
    Run region growing on each run folder with per-storey review.

    After each run the room map PNG is opened in the OS image viewer
    and the user is prompted with a flat menu of the three meaningful
    mode configurations (Watershed / Bottleneck+Voronoi ON / Bottleneck+
    Voronoi OFF).  The user can cycle freely between modes until
    satisfied, then accept to move to the next storey.
    """
    reporter.header("Stage 4/4 — Region Growing")

    multi = len(run_folders) > 1
    for idx, run_folder in enumerate(run_folders, 1):
        base_name = _infer_base_name(run_folder)

        # Start in whichever mode matches the current config default
        default_cfg = SegmentationConfig()
        if default_cfg.room_split_mode == "watershed":
            mode = "watershed"
        elif default_cfg.voronoi_enabled:
            mode = "bottleneck_on"
        else:
            mode = "bottleneck_off"

        # Track the temporary versioned PNG for this storey so we can
        # delete it before the next re-run (forces viewer refresh) and
        # again after accepting (leaves only the canonical _room_map.png).
        viewer_path = None

        while True:
            config = _config_for_mode(mode)
            mode_label = _MODE_LABELS[mode]
            stage_label = (f"Region Growing: Storey {idx} — {mode_label}"
                           if multi else f"Region Growing — {mode_label}")
            with reporter.stage(stage_label, log_dir=run_folder):
                result = run_room_segmentation(run_folder, base_name, config=config)

            # Remove the previous temporary viewer file so the next copy
            # is a fresh filename the OS viewer can't cache.
            if viewer_path and os.path.isfile(viewer_path):
                try:
                    os.remove(viewer_path)
                except OSError:
                    pass
                viewer_path = None


            # Copy the room map to a temporary versioned filename so the
            # OS image viewer shows a fresh window per run.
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
                break

            mode = choice  # cycle to chosen mode and loop

        # Cleanup: remove the last temporary preview file so the final
        # folder contains only the canonical _room_map.png.
        if viewer_path and os.path.isfile(viewer_path):
            try:
                os.remove(viewer_path)
            except OSError:
                pass

    return run_folders


def main():
    reporter.banner()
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
        preprocessed_path = stage_preprocessing(raw_file_path)
        run_folders = stage_ransac(preprocessed_path)
        run_folders = stage_clustering(run_folders)
        if run_folders is None:
            print("\n  Pipeline stopped — no storeys to process.")
            return
    elif entry == "ransac":
        preprocessed_path = pick_preprocessed_file()
        print(f"  Preprocessed input: {preprocessed_path}")
        run_folders = stage_ransac(preprocessed_path)
        run_folders = stage_clustering(run_folders)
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

    stage_region_growing(run_folders)

    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE")
    print("=" * 65)
    if raw_file_path is not None:
        print(f"  Input:         {raw_file_path}")
    if preprocessed_path is not None:
        print(f"  Preprocessed:  {preprocessed_path}")
    print(f"  Run folders:")
    for folder in run_folders:
        print(f"    → {folder}")


if __name__ == "__main__":
    main()
