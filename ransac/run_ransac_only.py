"""
RANSAC-Only Runner — Skip Storey Detection
===========================================
Runs RANSAC plane detection directly on the input cloud, skipping
storey detection entirely. Use this for fast iteration when debugging
or tuning RANSAC parameters.

Usage:
    python ransac/run_ransac_only.py

Edit `file_path` below to point to your preprocessed .ply file.
"""

import open3d as o3d
import numpy as np
import os
import sys
import time
from datetime import datetime

_RANSAC_DIR = os.path.dirname(os.path.abspath(__file__))
if _RANSAC_DIR not in sys.path:
    sys.path.insert(0, _RANSAC_DIR)
from pipeline import process_single_storey, PipelineConfig, RANDOM_SEED


# ── USER CONFIG ──────────────────────────────────────────────────────
file_path = r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542\office\office_bill_clearer_version_preprocessed.ply"
CONFIG = PipelineConfig(random_seed=RANDOM_SEED)
# ─────────────────────────────────────────────────────────────────────


def main():
    np.random.seed(RANDOM_SEED)

    full_filename = os.path.basename(file_path)
    base_name = os.path.splitext(full_filename)[0].replace("_preprocessed", "")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Use the new layout: outputs land under <input_parent>/run_<ts>/stages/...
    _project_root = os.path.dirname(_RANSAC_DIR)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from pipeline_paths import RunPaths
    paths = RunPaths.for_new_run(file_path, run_timestamp=timestamp)
    paths.ensure_run_skeleton()
    paths.ensure_storey_skeleton(0)
    run_folder = paths.run_dir

    print("=" * 65)
    print("  RANSAC PIPELINE — Single-Storey (No Storey Detection)")
    print("=" * 65)
    print(f"\n  File: {full_filename}")

    t_total = time.time()

    pcd = o3d.io.read_point_cloud(file_path)
    if len(pcd.points) == 0:
        raise ValueError(f"Empty point cloud: {file_path}")
    n_total = len(pcd.points)
    print(f"  Points: {n_total:,}")
    print(f"  Storey detection: SKIPPED")

    result = process_single_storey(pcd, run_folder, base_name, "")

    total_time = time.time() - t_total

    print(f"\n{'=' * 65}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'=' * 65}")
    print(f"  Input:      {full_filename}")
    print(f"  Storeys:    1")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  {result['run_folder']}")
    print(f"    Floor={result['n_floor']:,}  Ceiling={result['n_ceiling']:,}  "
          f"Walls={result['n_wall']:,}  Rest={result['n_rest']:,}  "
          f"({result.get('time_seconds', 0):.1f}s)")
    print()


if __name__ == "__main__":
    main()
