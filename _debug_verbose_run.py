"""
Non-interactive RANSAC + clustering driver with full stdout captured to a log.

Bypasses run_pipeline.py (interactive) and ransac/run.py's _storey_worker
(which redirects stdout to _ransac_bullets.log and discards everything except
UI marker lines). Runs sequentially so storey 1 / storey 2 output is interleaved
in chronological order.

Usage (Windows Python with open3d in 'pointcloud' env):
    python _debug_verbose_run.py
"""
import os
import sys
import time
from datetime import datetime

os.environ["PIPELINE_DEBUG"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ransac"))
sys.path.insert(0, os.path.join(HERE, "segmentation"))

import open3d as o3d
import numpy as np

from pipeline import (process_single_storey, PipelineConfig, RANDOM_SEED,
                      detect_storeys_voxel, build_storeys_from_hard_splits)
from clustering import run_clustering


PLY_PATH = (r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542"
            r"\office\office_bill_clearer_version_preprocessed.ply")
LOG_PATH = (r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542"
            r"\office\_DEBUG_full_verbose.log")


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def main():
    log_f = open(LOG_PATH, "w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log_f)
    sys.stderr = Tee(sys.__stderr__, log_f)

    print("=" * 78)
    print(f"  DEBUG VERBOSE RUN — {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 78)
    print(f"  Input: {PLY_PATH}")
    print(f"  Log:   {LOG_PATH}")

    cfg = PipelineConfig(random_seed=RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    pcd = o3d.io.read_point_cloud(PLY_PATH)
    print(f"  Loaded {len(pcd.points):,} points")

    input_dir = os.path.dirname(PLY_PATH)
    full_filename = os.path.basename(PLY_PATH)
    base_name = os.path.splitext(full_filename)[0].replace("_preprocessed", "")

    print(f"\n--- STOREY DETECTION ---")
    t0 = time.time()
    storeys = detect_storeys_voxel(pcd, cfg)
    print(f"  Detected {len(storeys)} storey(s) in {time.time()-t0:.1f}s")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    cloud_folder = os.path.join(input_dir, base_name)
    n_storeys = len(storeys)

    run_folders = []
    for s in storeys:
        idx = s["storey_index"]
        spcd = s["pcd"]

        if n_storeys == 1:
            run_folder = os.path.join(cloud_folder, f"Run_{timestamp}")
            storey_base = base_name
            storey_label = ""
        else:
            run_folder = os.path.join(cloud_folder, f"Storey_{idx}",
                                      f"Run_{timestamp}")
            storey_base = f"{base_name}_storey_{idx}"
            storey_label = f"Storey {idx}/{n_storeys}"

        os.makedirs(run_folder, exist_ok=True)

        print(f"\n{'='*78}")
        print(f"  STOREY {idx}/{n_storeys} — RANSAC ({len(spcd.points):,} pts)")
        print(f"  Run folder: {run_folder}")
        print(f"{'='*78}")
        t = time.time()
        process_single_storey(spcd, run_folder, storey_base, storey_label)
        print(f"\n  STOREY {idx} RANSAC done in {time.time()-t:.1f}s")

        print(f"\n{'='*78}")
        print(f"  STOREY {idx}/{n_storeys} — CLUSTERING")
        print(f"{'='*78}")
        t = time.time()
        run_clustering(run_folder, storey_base, visualize=False)
        print(f"\n  STOREY {idx} CLUSTERING done in {time.time()-t:.1f}s")

        run_folders.append(run_folder)

    print(f"\n{'='*78}")
    print(f"  DONE. Run folders:")
    for rf in run_folders:
        print(f"    {rf}")
    print(f"  Full log: {LOG_PATH}")

    log_f.close()


if __name__ == "__main__":
    main()
