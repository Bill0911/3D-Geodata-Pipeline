"""
Standalone headless pipeline driver — bypasses run_pipeline.py's rich UI.
Calls stage functions directly with sensible defaults for a Gaussian .lcc scan.

Usage:
    python _drive_pipeline.py <input_lcc_path>
"""

import os
import sys
import time
import glob

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pipeline_paths import RunPaths, stage_dir, logs_dir, is_new_layout

def _infer_base_name(run_folder):
    new_match = glob.glob(os.path.join(run_folder, "stages", "ransac", "*_floor.ply"))
    if new_match:
        return os.path.basename(new_match[0]).replace("_floor.ply", "")
    legacy_match = glob.glob(os.path.join(run_folder, "*_floor.ply"))
    if legacy_match:
        return os.path.basename(legacy_match[0]).replace("_floor.ply", "")
    parent = os.path.basename(os.path.dirname(run_folder))
    grandparent = os.path.basename(os.path.dirname(os.path.dirname(run_folder)))
    if parent.lower().startswith("storey_"):
        idx = parent.split("_")[-1]
        return f"{grandparent}_storey_{idx}"
    return grandparent


def main():
    if len(sys.argv) < 2:
        print("Usage: python _drive_pipeline.py <input_lcc_path>")
        sys.exit(1)

    raw_path = sys.argv[1]
    if not os.path.isfile(raw_path):
        print(f"ERROR: file not found: {raw_path}")
        sys.exit(1)

    print(f"[DRIVER] Input: {raw_path}")

    # ── Build run paths ──────────────────────────────────────────────────
    paths = RunPaths.for_new_run(raw_path)
    paths.ensure_run_skeleton()
    print(f"[DRIVER] Run folder: {paths.run_dir}")

    # ── Stage 1: Preprocessing ──────────────────────────────────────────
    print("\n[Stage 1/4] Preprocessing ...")
    t0 = time.time()
    from preprocessing import create_strategy, run_preprocessing
    strategy = create_strategy(raw_path)
    preprocessed_path = strategy.preprocess(raw_path, output_path=paths.preprocessed_ply)
    if not preprocessed_path or not os.path.isfile(preprocessed_path):
        print("ERROR: Preprocessing produced no output.")
        sys.exit(1)
    print(f"[Stage 1/4] Done in {time.time()-t0:.1f}s → {preprocessed_path}")

    # ── Stage 2: RANSAC ──────────────────────────────────────────────────
    print("\n[Stage 2/4] Storey detection + RANSAC ...")
    t0 = time.time()
    from ransac.run import detect_storeys_only, run_ransac_on_detected
    detection = detect_storeys_only(preprocessed_path, force_single=False)
    n_storeys = len(detection["storeys"])
    print(f"[Stage 2/4] {n_storeys} storey(s) detected")
    for st in detection["storeys"]:
        print(f"  Storey {st['storey_index']}: {len(st['pcd'].points):,} points")
    run_folders = run_ransac_on_detected(detection, paths=paths)
    print(f"[Stage 2/4] Done in {time.time()-t0:.1f}s → {len(run_folders)} run folder(s)")
    for f in run_folders:
        print(f"  {f}")

    # ── Stage 3: DBSCAN Clustering ───────────────────────────────────────
    print("\n[Stage 3/4] DBSCAN Clustering ...")
    t0 = time.time()
    from segmentation.clustering import run_clustering
    passed = []
    for run_folder in run_folders:
        base_name = _infer_base_name(run_folder)
        print(f"  Clustering: {base_name}")
        run_clustering(run_folder, base_name, visualize=False)
        passed.append(run_folder)
    run_folders = passed
    print(f"[Stage 3/4] Done in {time.time()-t0:.1f}s")

    # ── Stage 4: Region Growing ──────────────────────────────────────────
    print("\n[Stage 4/4] Region Growing ...")
    t0 = time.time()
    from segmentation.region_growing import run_room_segmentation
    from segmentation.config import SegmentationConfig
    config = SegmentationConfig(
        room_split_mode="watershed",
        bottleneck_enabled=False,
        voronoi_enabled=False,
    )

    rg_results = []
    from pipeline_paths import logs_dir as _logs_dir
    for run_folder in run_folders:
        base_name = _infer_base_name(run_folder)
        print(f"  Region growing: {base_name}")
        result = run_room_segmentation(run_folder, base_name, config=config)
        rg_results.append((run_folder, base_name, result))
        print(f"  → {result.get('n_rooms',0)} rooms, {result.get('total_area_m2',0):.1f} m²")
        map_p = result.get("map_path")
        if map_p:
            print(f"  → Map: {map_p}")
    print(f"[Stage 4/4] Done in {time.time()-t0:.1f}s")

    # ── Publish merged rooms.json ────────────────────────────────────────
    from pipeline_paths import merge_rooms_json
    from run_pipeline import _infer_base_name as _ibname
    per_storey_jsons = []
    for run_folder, base_name, _ in rg_results:
        if is_new_layout(run_folder):
            rg_dir = stage_dir(run_folder, "region_growing", create=False)
        else:
            rg_dir = run_folder
        candidates = [
            os.path.join(rg_dir, f"{base_name}_rooms.json"),
            os.path.join(run_folder, f"{base_name}_rooms.json"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                per_storey_jsons.append(c)
                print(f"[DRIVER] Per-storey JSON: {c}")
                break

    if per_storey_jsons:
        paths.ensure_result_dir()
        paths.write_run_timestamp_marker()
        merged = merge_rooms_json(
            per_storey_jsons,
            scan_name=paths.base,
            run_timestamp=paths.run_timestamp,
            output_path=paths.merged_rooms_json,
        )
        print(f"\n[DRIVER] Merged JSON: {paths.merged_rooms_json}")
        print(f"  {merged['n_storeys']} storey(s), {merged['total_rooms']} rooms, {merged['total_area_m2']:.1f} m²")

    # ── Print summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Input:        {raw_path}")
    print(f"  Run folder:   {paths.run_dir}")
    print(f"  Result JSON:  {paths.merged_rooms_json}")
    print(f"  Run folders:")
    for f in run_folders:
        print(f"    {f}")


if __name__ == "__main__":
    main()
