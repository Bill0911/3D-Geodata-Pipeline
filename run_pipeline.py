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
import subprocess
import sys

# Make sibling packages importable
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import questionary

from preprocessing import run_preprocessing
from preprocessing.cli import pick_input_file
from preprocessing.evaluate import evaluate_normals
from ransac.run import detect_storeys_only, run_ransac_on_detected
from ransac.evaluate import evaluate_ransac
from segmentation.clustering import run_clustering
from segmentation.region_growing import run_room_segmentation
from segmentation.config import SegmentationConfig


def prompt_choice(question: str, choices: list) -> str:
    """
    Show an interactive arrow-key selection prompt.

    `choices` is a list of (label, value) tuples. The selected value is
    returned. If the user picks "quit", the pipeline aborts immediately.
    A KeyboardInterrupt (Ctrl+C) also aborts cleanly.
    """
    labels = [label for label, _ in choices]
    try:
        answer = questionary.select(question, choices=labels).ask()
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
        print("\n" + "=" * 65)
        print("  STAGE 1/4 — PREPROCESSING")
        print("=" * 65)
        preprocessed_path = run_preprocessing(file_path)
        if preprocessed_path is None:
            print("\nPreprocessing returned no output — aborting.")
            sys.exit(1)

        result = evaluate_normals(preprocessed_path, source_path=file_path)
        grade = result["grade"]

        if grade == "PASS":
            print(f"\n  Normal quality: PASS — proceeding to RANSAC.")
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
            print(f"  Proceeding despite {grade} grade.")
            return preprocessed_path
        # else: "rerun" → loop and re-run preprocessing


def stage_ransac(preprocessed_path: str):
    """
    Run storey detection, confirm with user if multi-storey looks wrong,
    then run RANSAC on the detected storeys.
    """
    print("\n" + "=" * 65)
    print("  STAGE 2/4 — RANSAC (storey detection + plane extraction)")
    print("=" * 65)

    force_single = False
    while True:
        detection = detect_storeys_only(
            preprocessed_path, force_single=force_single,
        )
        n = len(detection["storeys"])
        print(f"\n  Storey detection: {n} storey(s) found.")

        if n > 1 and not force_single:
            for s in detection["storeys"]:
                idx = s["storey_index"]
                pts = len(s["pcd"].points)
                print(f"    Storey {idx}: {pts:,} points")
            choice = prompt_choice(
                f"Building detected as {n} storeys. Does this look correct?",
                [
                    ("Yes, looks correct — proceed",                          "proceed"),
                    ("No, single-storey was wrongly split — re-run",          "rerun"),
                    ("Quit",                                                   "quit"),
                ],
            )
            if choice == "rerun":
                print("  → Re-running detection with force_single_storey=True")
                force_single = True
                continue

        break

    run_folders = run_ransac_on_detected(detection)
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
    print("\n" + "=" * 65)
    print("  STAGE 3/4 — DBSCAN CLUSTERING")
    print("=" * 65)

    passed_folders = []

    for run_folder in run_folders:
        base_name = _infer_base_name(run_folder)
        print(f"\n  Folder:    {run_folder}")
        print(f"  Base name: {base_name}")

        result = evaluate_ransac(run_folder, base_name)
        grade = result["grade"]

        if grade == "SKIP":
            print("  Cannot evaluate — skipping health check.")
        elif grade != "PASS":
            choices = [
                ("Proceed to Clustering",                         "proceed"),
                ("Skip this storey — continue with the rest",     "skip"),
                ("Stop here — inspect outputs before continuing", "stop"),
                ("Quit",                                          "quit"),
            ]
            choice = prompt_choice(
                f"RANSAC health: {grade}. How do you want to proceed?",
                choices,
            )
            if choice == "skip":
                print(f"  Skipping {base_name}.")
                continue
            if choice == "stop":
                print(f"\n  Stopping before clustering.")
                print(f"  Inspect the outputs in:\n    {run_folder}")
                print(f"  Then run clustering manually:\n"
                      f"    python segmentation/clustering.py")
                return None

        print(f"\n  Running clustering on: {base_name}")
        try:
            run_clustering(run_folder, base_name, visualize=True)
            passed_folders.append(run_folder)
        except Exception as e:
            print(f"\n  ERROR during clustering of {base_name}: {e}")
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


def stage_region_growing(run_folders: list) -> list:
    """
    Run region growing on each run folder with per-storey review.

    After each run the room map PNG is opened in the OS image viewer
    and the user is prompted.  Choosing "re-run" toggles Voronoi and
    loops back — the prompt keeps appearing until the user accepts.
    """
    print("\n" + "=" * 65)
    print("  STAGE 4/4 — REGION GROWING (Room Segmentation)")
    print("=" * 65)

    for run_folder in run_folders:
        base_name = _infer_base_name(run_folder)
        print(f"\n  Folder:    {run_folder}")
        print(f"  Base name: {base_name}")

        voronoi_on = SegmentationConfig().voronoi_enabled  # current default

        while True:
            config = SegmentationConfig(voronoi_enabled=voronoi_on)
            voronoi_status = "ON" if voronoi_on else "OFF"
            print(f"\n  Running Region Growing (Voronoi: {voronoi_status})...")
            result = run_room_segmentation(run_folder, base_name, config=config)

            # Open the room map in the OS image viewer (non-blocking)
            map_path = result.get("map_path")
            if map_path and os.path.isfile(map_path):
                print(f"\n  Opening room map: {map_path}")
                _open_image(map_path)

            toggle_label = "OFF" if voronoi_on else "ON"
            n_rooms = result["n_rooms"]
            total_area = result["total_area_m2"]
            choice = prompt_choice(
                f"Region Growing (Voronoi {voronoi_status}): "
                f"{n_rooms} room(s), {total_area:.1f} m2 total. "
                f"Satisfied with the result?",
                [
                    ("Yes — accept and continue",                        "accept"),
                    (f"No — re-run with Voronoi {toggle_label}",         "rerun"),
                    ("Quit",                                             "quit"),
                ],
            )

            if choice == "accept":
                break

            # Toggle and loop
            voronoi_on = not voronoi_on

    return run_folders


def main():
    print("=" * 65)
    print("  3D GEODATA PIPELINE")
    print("=" * 65)

    raw_file_path = pick_input_file()
    print(f"  Input: {raw_file_path}")

    preprocessed_path = stage_preprocessing(raw_file_path)
    run_folders = stage_ransac(preprocessed_path)

    run_folders = stage_clustering(run_folders)
    if run_folders is None:
        print("\n  Pipeline stopped — no storeys to process.")
        return

    stage_region_growing(run_folders)

    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE")
    print("=" * 65)
    print(f"  Input:         {raw_file_path}")
    print(f"  Preprocessed:  {preprocessed_path}")
    print(f"  RANSAC outputs:")
    for folder in run_folders:
        print(f"    → {folder}")


if __name__ == "__main__":
    main()
