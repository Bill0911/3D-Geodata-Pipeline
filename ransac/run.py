"""
Full Pipeline Runner — Storey Detection + RANSAC
=================================================
Loads a preprocessed point cloud, detects storeys, then runs RANSAC
plane detection on each storey (parallel or sequential).

Usage:
    python ransac/run.py

Edit `file_path` below to point to your preprocessed .ply file.
"""

import open3d as o3d
import numpy as np
import os
import sys
import time
import multiprocessing as mp
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

# Force the "spawn" start method for the per-storey worker pool. On Linux the
# default is "fork", which deadlocks here: forking after Open3D/OpenBLAS have
# started their internal thread pools leaves the child holding locked mutexes,
# so workers hang (futex_wait) at the first Open3D call. "spawn" starts a clean
# interpreter — matching Windows' default — and is safe because workers receive
# only a temp .ply path (no in-memory point cloud is pickled across the fork).
_MP_CONTEXT = mp.get_context("spawn")

# Add ransac/ to path for pipeline imports
_RANSAC_DIR = os.path.dirname(os.path.abspath(__file__))
if _RANSAC_DIR not in sys.path:
    sys.path.insert(0, _RANSAC_DIR)
from pipeline import (process_single_storey, PipelineConfig, RANDOM_SEED,
                       detect_storeys_voxel, build_storeys_from_hard_splits)


# ── USER CONFIG ──────────────────────────────────────────────────────
file_path = r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542\office\office_bill_clearer_version_preprocessed.ply"
CONFIG = PipelineConfig(random_seed=RANDOM_SEED, layer_stacking_enabled=True)
# ─────────────────────────────────────────────────────────────────────


def _storey_worker(storey_ply_path, run_folder, base_name, storey_label):
    """Worker for ProcessPoolExecutor — loads PLY and runs RANSAC.

    All stdout/stderr (Python prints, Open3D native logging, tracebacks)
    is redirected into ``<run_folder>/logs/_ransac_bullets.log`` (new layout)
    or ``<run_folder>/_ransac_bullets.log`` (legacy) so it cannot interleave
    with the parent's live spinner. The orchestrator reads the log after the
    worker finishes and surfaces the ``_ui()`` marker lines as sub-bullets
    under "Storey N".
    """
    os.makedirs(run_folder, exist_ok=True)
    # Project root must be on sys.path so the worker process can import
    # ``pipeline_paths`` (workers spawn fresh interpreters).
    _project_root = os.path.dirname(_RANSAC_DIR)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from pipeline_paths import logs_dir
    log_path = os.path.join(logs_dir(run_folder), "_ransac_bullets.log")
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    # OS-level redirect so Open3D / C extensions are silenced too.
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    os.close(log_fd)
    # Re-point Python-level streams at the new fd 1 / fd 2 with line buffering.
    sys.stdout = os.fdopen(1, "w", buffering=1, encoding="utf-8",
                            closefd=False)
    sys.stderr = os.fdopen(2, "w", buffering=1, encoding="utf-8",
                            closefd=False)
    pcd = o3d.io.read_point_cloud(storey_ply_path)
    print(f"\n  [{storey_label}] Worker started — {len(pcd.points):,} pts")
    result = process_single_storey(pcd, run_folder, base_name, storey_label)
    result["_log_path"] = log_path
    return result


def detect_storeys_only(ply_path, cfg=None, force_single=False):
    """
    Load a preprocessed .ply and run storey detection only (no RANSAC).

    Returns
    -------
    dict with keys:
        pcd          : loaded Open3D point cloud
        storeys      : list of storey dicts (each with 'storey_index' and 'pcd')
        base_name    : basename of the cloud (without _preprocessed suffix)
        input_dir    : directory containing the input file
        full_filename: original filename
    """
    cfg = cfg or CONFIG

    input_dir = os.path.dirname(ply_path)
    full_filename = os.path.basename(ply_path)
    base_name = os.path.splitext(full_filename)[0].replace("_preprocessed", "")

    pcd = o3d.io.read_point_cloud(ply_path)
    if len(pcd.points) == 0:
        raise ValueError(f"Empty point cloud: {ply_path}")

    if force_single or cfg.force_single_storey:
        print(f"\n  FORCE_SINGLE_STOREY → skipping detection")
        storeys = [{'storey_index': 1, 'pcd': pcd}]
    elif cfg.force_split_heights:
        print(f"\n  MANUAL SPLIT HEIGHTS → {cfg.force_split_heights}")
        storeys = build_storeys_from_hard_splits(
            pcd, sorted(cfg.force_split_heights))
    else:
        detect_start = time.time()
        storeys = detect_storeys_voxel(pcd, cfg)
        print(f"  Detection time: {time.time() - detect_start:.1f}s")

    return {
        "pcd": pcd,
        "storeys": storeys,
        "base_name": base_name,
        "input_dir": input_dir,
        "full_filename": full_filename,
    }


def run_ransac_on_detected(detection, cfg=None, paths=None):
    """
    Run RANSAC on the storeys produced by detect_storeys_only().

    Returns the list of run-folder paths suitable for downstream stages
    (clustering, region growing). For multi-storey, each entry is the
    storey-rooted folder ``<run>/storey_<N>/``; for single-storey it's the
    run folder itself.

    Parameters
    ----------
    paths : pipeline_paths.RunPaths, optional
        The orchestrator's run-paths bundle. When provided, RANSAC writes
        into the new layout under ``paths.run_dir``. When ``None`` (e.g.
        called from the standalone CLI) a fresh ``RunPaths`` is constructed
        so the standalone path still produces the new layout.
    """
    cfg = cfg or CONFIG
    np.random.seed(RANDOM_SEED)

    pcd           = detection["pcd"]
    storeys       = detection["storeys"]
    base_name     = detection["base_name"]
    input_dir     = detection["input_dir"]
    full_filename = detection["full_filename"]

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Project root on sys.path for ``pipeline_paths`` import (matches worker).
    _project_root = os.path.dirname(_RANSAC_DIR)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from pipeline_paths import RunPaths

    if paths is None:
        paths = RunPaths.for_new_run(
            os.path.join(input_dir, full_filename), run_timestamp=timestamp)
    paths.n_storeys = max(1, len(storeys))
    paths.ensure_run_skeleton()

    print("=" * 65)
    print("  RANSAC PIPELINE — Unified Single/Multi-Storey (Parallel)")
    print("=" * 65)
    print(f"\n  File: {full_filename}")
    print(f"  Points: {len(pcd.points):,}")

    is_parallel = False
    t_total = time.time()

    n_storeys = len(storeys)

    if n_storeys == 1:
        print(f"\n  The building is Single-Storey")
        run_folder = paths.storey(0).storey_root
        paths.ensure_storey_skeleton(0)
        result = process_single_storey(
            storeys[0]['pcd'], run_folder, base_name, "")
        all_results = [result]

    else:
        max_workers = cfg.max_parallel_storeys or min(n_storeys, os.cpu_count() or 4)
        is_parallel = max_workers > 1
        mode = f"PARALLEL ({max_workers} workers)" if is_parallel else "SEQUENTIAL"
        print(f"\n  The building is Multi-Storey — {n_storeys} storeys, {mode}")

        temp_dir = paths.temp_storeys_dir
        os.makedirs(temp_dir, exist_ok=True)

        worker_args = []
        for s in storeys:
            idx = s['storey_index']
            temp_path = os.path.join(temp_dir, f"storey_{idx}.ply")
            o3d.io.write_point_cloud(temp_path, s['pcd'])

            paths.ensure_storey_skeleton(idx)
            storey_paths = paths.storey(idx)
            storey_run_folder = storey_paths.storey_root
            storey_base = storey_paths.base_name
            storey_label = f"Storey {idx}/{n_storeys}"

            worker_args.append(
                (temp_path, storey_run_folder, storey_base, storey_label))

        pool_start = time.time()

        if is_parallel:
            all_results = [None] * n_storeys
            with ProcessPoolExecutor(
                    max_workers=max_workers, mp_context=_MP_CONTEXT) as executor:
                futures = {
                    executor.submit(_storey_worker, *args): i
                    for i, args in enumerate(worker_args)
                }
                for future in as_completed(futures):
                    i = futures[future]
                    try:
                        result = future.result()
                        result['storey_index'] = i + 1
                        all_results[i] = result
                        print(f"\n  Storey {i + 1} done: "
                              f"{result['time_seconds']:.1f}s")
                    except Exception as e:
                        print(f"\n  ERROR Storey {i + 1}: {e}")
                        all_results[i] = {
                            'run_folder': worker_args[i][1],
                            'n_floor': 0, 'n_ceiling': 0,
                            'n_wall': 0, 'n_rest': 0,
                            'time_seconds': 0,
                            'storey_index': i + 1,
                            'error': str(e)
                        }
        else:
            all_results = []
            for args in worker_args:
                result = _storey_worker(*args)
                result['storey_index'] = len(all_results) + 1
                all_results.append(result)

        pool_elapsed = time.time() - pool_start

        try:
            for args in worker_args:
                if os.path.exists(args[0]):
                    os.remove(args[0])
            os.rmdir(temp_dir)
        except OSError:
            pass

        meta = {
            'n_storeys': n_storeys,
            'timestamp': timestamp,
            'parallel_workers': max_workers,
            'process_time_seconds': pool_elapsed,
            'storey_folders': [r['run_folder'] for r in all_results],
        }
        np.save(paths.multistorey_meta_npy, meta, allow_pickle=True)

    total_time = time.time() - t_total

    print(f"\n{'=' * 65}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'=' * 65}")
    print(f"  Input:      {full_filename}")
    print(f"  Storeys:    {n_storeys}")
    print(f"  Total time: {total_time:.1f}s")

    if n_storeys > 1 and is_parallel:
        storey_times = [r.get('time_seconds', 0) for r in all_results]
        sequential_est = sum(storey_times)
        if sequential_est > 0:
            print(f"  Sequential est: {sequential_est:.1f}s")
            print(f"  Parallel actual: {pool_elapsed:.1f}s "
                  f"({sequential_est / pool_elapsed:.1f}x speedup)")

    for r in all_results:
        label = f"  Storey {r.get('storey_index', 1)}: " if n_storeys > 1 else "  "
        if r.get('error'):
            print(f"{label}ERROR — {r['error']}")
        else:
            print(f"{label}{r['run_folder']}")
            print(f"    Floor={r['n_floor']:,}  Ceiling={r['n_ceiling']:,}  "
                  f"Walls={r['n_wall']:,}  Rest={r['n_rest']:,}  "
                  f"({r.get('time_seconds', 0):.1f}s)")

    if n_storeys > 1:
        print(f"\n  NEXT STEPS:")
        print(f"  Run clustering.py and region_growing.py on each storey:")
        for r in all_results:
            if not r.get('error'):
                print(f"    → {r['run_folder']}")
    print()

    return [r['run_folder'] for r in all_results if not r.get('error')]


def main(ply_path=None, cfg=None, force_single=False):
    """Standalone entry point — detect storeys then run RANSAC on all."""
    ply_path = ply_path or file_path
    cfg = cfg or CONFIG
    detection = detect_storeys_only(ply_path, cfg=cfg, force_single=force_single)
    return run_ransac_on_detected(detection, cfg=cfg)


if __name__ == "__main__":
    main()
