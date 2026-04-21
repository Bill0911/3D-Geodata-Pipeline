---
name: pipeline-orchestration
description: Top-level orchestration glue for the 3D point cloud segmentation pipeline — run_pipeline.py. Use when working on the interactive CLI flow, quality-gate prompts (normal quality, storey confirmation, RANSAC health, Voronoi toggle), base_name inference for single- and multi-storey run folders, the OS image-viewer helper (including WSL path handling), or when you need to short-circuit / re-enter a single stage manually. Does NOT cover the per-stage algorithms — load preprocessing, ransac, wall-detection, storey-detection, dbscan-clustering, or area-measurement for those.
---

# Pipeline Orchestration

## Load this skill when

- Editing `run_pipeline.py` or any of its stage wrappers (`stage_preprocessing`, `stage_ransac`, `stage_clustering`, `stage_region_growing`)
- Adding, removing, or changing an **interactive quality gate** (normal quality, storey confirmation, RANSAC health check, Voronoi toggle)
- Modifying `_infer_base_name()` or the run folder layout convention
- Touching the OS image-viewer helper `_open_image()` (especially WSL path conversion)
- Deciding how to **re-run a single stage manually** (skipping the file picker and upstream stages)
- Debugging "the pipeline aborted silently" / "nothing happens after stage N" symptoms

This skill is **only** about the top-level glue. All real domain logic lives in the 6 stage skills listed under Architecture Notes — load one of those instead when the question is about the algorithm itself.

## Stage Overview

`run_pipeline.py` is a thin interactive orchestrator that chains four domain stages together:

```
pick_input_file
      │
      ▼
  STAGE 1/4  Preprocessing ──► evaluate_normals ──► [Normal Quality Gate]
      │
      ▼
  STAGE 2/4  Storey detection ──► [Multi-storey Confirmation Gate] ──► RANSAC (per storey, parallel)
      │
      ▼
  STAGE 3/4  evaluate_ransac ──► [RANSAC Health Gate] ──► DBSCAN Clustering (per storey)
      │
      ▼
  STAGE 4/4  Region Growing ──► open room_map.png ──► [Voronoi Toggle Gate, loops]
      │
      ▼
  PIPELINE COMPLETE
```

**Entry point:** `main()` — no arguments, opens a file picker, drives everything else.

**Key invariant:** the orchestrator owns all user interaction. The stage modules (`preprocessing`, `ransac`, `segmentation.clustering`, `segmentation.region_growing`) are non-interactive by design so they can also be driven from scripts, notebooks, or batch runners.

## Interactive Gates

There are exactly four decision points where the pipeline pauses for user input. All of them route through `prompt_choice()` and accept "Quit" as a universal escape.

| Gate | Where | Triggered when | Options |
|------|-------|----------------|---------|
| 1. Normal Quality | `stage_preprocessing`, after `evaluate_normals` | `grade != "PASS"` (WARN or FAIL) | Re-run preprocessing / Proceed / Quit |
| 2. Storey Confirmation | `stage_ransac`, after `detect_storeys_only` | `n_storeys > 1 and not force_single` | Proceed / Re-run with `force_single_storey=True` / Quit |
| 3. RANSAC Health | `stage_clustering`, per folder | `grade not in ("PASS", "SKIP")` | Proceed / Skip this storey / Stop / Quit |
| 4. Voronoi Toggle | `stage_region_growing`, per folder | After every region-growing run | Accept / Re-run with Voronoi flipped / Quit |

Gates 1 and 4 are **loop gates** — "re-run" sends control back to the top of the `while True:` block in that stage. Gates 2 and 3 are **one-shot** decisions per folder.

### Normal Quality Gate (Stage 1)

Only PASS auto-proceeds. WARN and FAIL both prompt. The aligned-percentage in the prompt text comes from `result["aligned_frac"] * 100` — if you add a new grade, make sure it still supplies `aligned_frac`.

"Re-run" re-invokes `run_preprocessing(file_path)` on the **original raw file** (not the preprocessed output). This means parameter changes to `PreprocessingConfig` won't be picked up unless the user has also edited `preprocessing/config.py` between runs — there is no in-CLI parameter editor.

### Storey Confirmation Gate (Stage 2)

Prints per-storey point counts before prompting. "Re-run" sets `force_single = True` and loops back to `detect_storeys_only()` — this is the **only** way the orchestrator writes to a stage config, and it bypasses `PipelineConfig` entirely (it's a direct kwarg to `detect_storeys_only`). See `storey-detection` skill for the semantics of `force_single_storey`.

If the user confirms (or the cloud is already single-storey), `run_ransac_on_detected(detection)` runs RANSAC per-storey, in parallel when `max_parallel_storeys > 1`, and returns a list of run folder paths.

### RANSAC Health Gate (Stage 3)

Runs **per run_folder** — so in a 3-storey building, the user may be prompted up to 3 times. Four outcomes:

- **proceed:** continue to `run_clustering()` for this folder
- **skip:** `continue` the loop — this folder is dropped from `passed_folders`
- **stop:** `return None` from `stage_clustering()`, which halts `main()` before region growing
- **quit:** global abort via `prompt_choice` → `sys.exit(0)`

Clustering also has its own `try/except` failure handler — if `run_clustering()` raises, the user gets a skip/stop/quit prompt (only if there's more than one folder; single-storey runs can't skip).

⚠ **`run_clustering(..., visualize=True)` on line 224 blocks on Open3D windows.** For overnight or headless runs, patch this to `visualize=False` — the orchestrator does not expose this as a flag.

### Voronoi Toggle Gate (Stage 4)

This gate **loops until the user accepts**. Each iteration:

1. Construct `SegmentationConfig(voronoi_enabled=voronoi_on)`
2. Run region growing
3. Open the room map PNG in the OS viewer (non-blocking)
4. Prompt — "accept" breaks out; "re-run" flips `voronoi_on` and loops

Only `voronoi_enabled` is toggled between iterations. All other segmentation config stays at defaults. If the user wants to tweak `bottleneck_*`, `wall_barrier_mode`, or `watershed_*` parameters mid-run, they have to stop the pipeline and edit `segmentation/config.py` (or invoke `run_room_segmentation` manually — see "Running a Single Stage Manually" below).

The initial `voronoi_on` value is read via `SegmentationConfig().voronoi_enabled` (line 295). This instantiates the dataclass just to read its default — a harmless but stylistically noisy pattern. If you change the default in `segmentation/config.py`, this gate picks it up automatically.

## `_infer_base_name()` — Run Folder Conventions

The base name is the filename prefix RANSAC and downstream stages use for their output files (`<base_name>_floor.ply`, `<base_name>_walls.ply`, etc.). `_infer_base_name(run_folder)` derives it from the folder contents:

```
1. Glob <run_folder>/*_floor.ply.
2. If found: base_name = filename without "_floor.ply" suffix.
3. If not found: fall back to grandparent directory name.
   - Parent starts with "storey_" (case-insensitive)
     → "<grandparent>_storey_<index>"
   - Otherwise → just <grandparent>
```

**Expected folder layouts:**

| Layout | Run folder | Inferred base name |
|--------|-----------|-------------------|
| Single-storey | `.../scan_raw/Run_20260418_1502/` | `scan_raw` (from `scan_raw_floor.ply`) |
| Multi-storey | `.../scan_raw/Storey_1/Run_20260418_1502/` | `scan_raw_storey_1` |
| Multi-storey (no floor.ply yet) | `.../scan_raw/Storey_2/Run_20260418_1502/` | `scan_raw_storey_2` (grandparent fallback) |

The fallback matters because `stage_clustering` runs **before** `_structural_filled.ply` exists, but RANSAC has already written `_floor.ply` — the glob hits in practice. The fallback is a safety net for edge cases where the pipeline is restarted from stage 3 or 4 and `_floor.ply` has been moved.

If you change the run folder layout (e.g. add a `Variant_<name>` subdirectory), update `_infer_base_name()` in the same commit — otherwise downstream stages will look for files with the wrong prefix and raise `FileNotFoundError`.

## `_open_image()` — OS Image Viewer Helper

Opens a file with the OS default viewer, non-blocking. Used only for the Stage 4 room map preview.

Platform dispatch:

| Platform | Detection | Command |
|----------|-----------|---------|
| Windows | `sys.platform == "win32"` | `cmd.exe /c start "" <path>` |
| WSL | `"microsoft" in os.uname().release.lower()` | `cmd.exe /c start "" <windows_path>` |
| macOS | `sys.platform == "darwin"` | `open <path>` |
| Linux | else | `xdg-open <path>` |

**WSL path conversion:** if the path starts with `/mnt/<drive>/...`, it's converted to `<DRIVE>:\...\...` before being passed to `cmd.exe`. Only the `/mnt/<drive>/` prefix is handled — paths elsewhere in the WSL filesystem (e.g. `/home/...`, `/tmp/...`) will be passed through as-is, which `cmd.exe start` cannot resolve.

⚠ **Two known fragilities in the platform check:**
1. `os.uname()` doesn't exist on native Windows. The function relies on Python's short-circuit evaluation of `sys.platform == "win32" or ...` — if you ever reorder or restructure that condition, native Windows will `AttributeError`.
2. The WSL detection string matches both WSL1 and WSL2 (`"Microsoft"` in `/proc/version`), but is case-sensitive unless you keep `.lower()`.

Any exception during open is caught and printed — the pipeline never aborts because the viewer failed. If you see "Could not open image viewer" in output, it's safe to ignore; the PNG is still saved.

## Running a Single Stage Manually

The orchestrator is convenient but not mandatory. Each stage can be invoked standalone for debugging, parameter sweeps, or re-runs after fixing upstream output by hand.

### Re-run from Clustering (skip preprocessing + RANSAC)

```python
from run_pipeline import _infer_base_name, stage_clustering, stage_region_growing
run_folders = ["/path/to/scan_raw/Run_20260418_1502"]
run_folders = stage_clustering(run_folders)
stage_region_growing(run_folders)
```

### Run clustering non-interactively

```python
from segmentation.clustering import run_clustering
run_clustering(run_folder, base_name, visualize=False)   # no Open3D pop-ups
```

### Run region growing with custom config

```python
from segmentation.config import SegmentationConfig
from segmentation.region_growing import run_room_segmentation

cfg = SegmentationConfig(
    wall_barrier_mode="ransac_lines",
    room_split_mode="watershed",
    voronoi_enabled=False,
)
result = run_room_segmentation(run_folder, base_name, config=cfg)
```

This path skips all interactive gates — useful for batch evaluation over a dataset.

### Re-run RANSAC only

```python
from ransac.run import detect_storeys_only, run_ransac_on_detected
detection = detect_storeys_only(preprocessed_path, force_single=False)
run_folders = run_ransac_on_detected(detection)
```

## Aborting the Pipeline

Three exit paths:

| Trigger | Where | Behavior |
|---------|-------|----------|
| Select "Quit" at any prompt | `prompt_choice()` | `sys.exit(0)` — clean shutdown |
| Ctrl+C during a questionary prompt | `prompt_choice()` KeyboardInterrupt branch | `sys.exit(0)` |
| Select "Stop" in Stage 3 | `stage_clustering` | Returns `None` → `main()` skips Stage 4 but prints summary |
| Exception in clustering | `stage_clustering` try/except | User gets skip/stop/quit sub-prompt |

Preprocessing returning `None` is treated as a hard failure — `sys.exit(1)`, no prompt.

## Troubleshooting

### "File picker opens but no file can be selected"
- **Symptom:** `pick_input_file()` returns nothing; script exits silently.
- **Cause:** The picker is in `preprocessing/cli.py`, which uses tkinter. On headless servers (or WSL without X-server), tkinter fails.
- **Solution:** Invoke `main()` workflow manually: call `run_preprocessing(path)` directly with a hardcoded path, then drive the remaining stages from a script (see "Running a Single Stage Manually" above).

### "Nothing happens after storey detection"
- **Symptom:** `n_storeys: 3 storey(s) found` prints, then the pipeline hangs.
- **Cause:** `questionary.select` needs a proper TTY. If stdin is redirected or the script runs inside a non-interactive shell, the prompt never resolves.
- **Solution:** Run from a real terminal. For scripted/CI use, patch `prompt_choice()` to read from an environment variable or always return a default.

### "_infer_base_name returned the wrong name"
- **Symptom:** Clustering or region growing fails with `FileNotFoundError: <wrong_prefix>_floor.ply`.
- **Cause:** The run folder doesn't follow the expected layout. Most likely either (a) it's empty because RANSAC failed upstream, or (b) the parent directory doesn't start with "storey_" for a multi-storey layout.
- **Solution:** Check the folder contents. If `_floor.ply` exists but has an unexpected prefix, the glob will still pick it up — the issue is upstream. If the folder is empty, re-run RANSAC. If the layout is intentional but non-standard, override by passing `base_name` explicitly to the stage functions.

### "Room map doesn't open but region growing succeeded"
- **Symptom:** `Opening room map: ...` prints but nothing appears.
- **Cause:** On WSL, paths outside `/mnt/` can't be opened by `cmd.exe start`. On headless Linux, `xdg-open` fails silently if no viewer is installed.
- **Solution:** Open `<run_folder>/<base_name>_room_map.png` manually. This does not affect pipeline correctness — the PNG and JSON are already on disk.

### "Voronoi toggle gate never exits"
- **Symptom:** User keeps selecting "Re-run" hoping for a different result; same map appears.
- **Cause:** Only `voronoi_enabled` is flipped between iterations. If the underlying issue is wall barrier completeness or doorway detection, toggling Voronoi won't help.
- **Solution:** Quit the pipeline, inspect `_structural_filled.ply` and `_walls_cleaned.ply`, then re-enter Stage 4 manually (see "Running a Single Stage Manually") with an edited `SegmentationConfig` — e.g. `wall_barrier_mode="ransac_lines"`, tighter `wall_closing_iters`, or different `room_split_mode`.

### "run_clustering blocks forever on overnight runs"
- **Symptom:** Pipeline stalls at "Running clustering on: ..." with no keyboard available.
- **Cause:** Line 224 passes `visualize=True`, which opens blocking Open3D windows.
- **Solution:** For unattended runs, edit line 224 to `visualize=False`, or invoke `run_clustering(..., visualize=False)` from a script instead of `run_pipeline.py`.

## Architecture Notes

### The orchestrator owns interaction; stages don't

`run_preprocessing`, `detect_storeys_only`, `run_ransac_on_detected`, `run_clustering`, and `run_room_segmentation` are all non-interactive. Every prompt, every retry loop, every `sys.exit` call lives in `run_pipeline.py`. This split exists so the stage modules can be driven from notebooks, batch scripts, and tests without dragging in `questionary` or tkinter.

When adding a new gate, put the user interaction in `run_pipeline.py` and expose a non-interactive kwarg on the stage function. Do not call `input()`, `questionary.*`, or `print` prompts from inside a stage module.

### Stage coupling is by filesystem, not return values

Each stage writes files to a run folder; the next stage reads them. The only return values that matter for chaining are:

- `run_preprocessing` → path to `_preprocessed.ply`
- `run_ransac_on_detected` → list of run folder paths
- `run_clustering` → nothing (side-effect only)
- `run_room_segmentation` → dict with `map_path`, `n_rooms`, `total_area_m2` (used only for the prompt text)

This means any stage can be restarted from its input files as long as the files exist. See `ransac` skill's "Output Contract" for the critical `_plane_models.npy` inter-stage contract.

### The health checks are advisory, not blocking

`evaluate_normals` and `evaluate_ransac` never stop the pipeline on their own — they only grade. The user is always the one who decides whether to proceed. This is deliberate: both evaluators are heuristic and would produce false FAILs on unusual scans. When you add a new grade level or metric, make sure it only produces a grade and metadata — do not raise.

### Cross-references

For the algorithms and parameters each stage operates on:

- `preprocessing` — normal estimation, voxel downsampling, `evaluate_normals` grading
- `ransac` — plane detection, multi-pass wall extraction, `PipelineConfig`, `evaluate_ransac`
- `storey-detection` — `detect_storeys_voxel`, `force_single_storey`, `force_split_heights`
- `wall-detection` — all wall-specific passes, recovery mechanisms, furniture filters
- `dbscan-clustering` — `run_clustering`, wall reclamation, REST classification, gap fill
- `area-measurement` — `run_room_segmentation`, `SegmentationConfig`, Voronoi vs bottleneck vs watershed
- `file-handling` — supported input formats for `pick_input_file` (`.ply`, `.las`, `.laz`, `.lcc`)
