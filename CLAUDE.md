# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

3D point cloud processing pipeline for indoor building scans. Takes raw LiDAR (.ply, .las, .laz) or Gaussian Splatting (.lcc) scans and processes them through four phases: preprocessing → RANSAC plane detection → DBSCAN clustering → room segmentation + area calculation.

## Running the Pipeline

```bash
pip install -r requirements.txt

# Recommended: unified interactive runner with file picker dialog
python run_pipeline.py

# Or run individual stages standalone (edit hardcoded file_path at top of each script):
python ransac/run.py                  # Storey detection + RANSAC
python ransac/run_ransac_only.py      # RANSAC only (faster, skip storey detection)
python segmentation/clustering.py     # DBSCAN clustering + furniture removal + gap fill
python segmentation/region_growing.py # Room segmentation + area calculation
```

Preprocessing has no standalone script — invoke it via `from preprocessing import run_preprocessing; run_preprocessing(file_path)` or let `run_pipeline.py` handle it.

## Running Tests

```bash
pip install pytest
pytest                              # all tests
pytest tests/test_geometry.py       # single file
pytest -k "test_centroid"           # by name pattern
```

Tests use synthetic point clouds — no real scan data needed.
- `test_file_loader.py` — format dispatch, .ply loading, error handling
- `test_preprocessing_config.py` — config factory methods and defaults
- `test_preprocessing_base.py` — centering, SOR, normals
- `test_geometry.py` — PCA, shape descriptors, plane math, basis vectors
- `test_storey_separation.py` — 3D voxel storey detection, hard boundaries, no-overlap
- `test_adaptive_flatness.py` — adaptive flatness thresholds
- `test_normal_helpers.py` — normal estimation helpers
- `test_region_growing.py` — room segmentation logic

## Architecture

Stages communicate via intermediate `.ply` + `.npy` files in a per-scan run folder.

### Stage 1 — Preprocessing (`preprocessing/`)
- Strategy pattern: `LiDARPreprocessingStrategy` or `GaussianPreprocessingStrategy` (auto-selected by file extension)
- Voxel downsampling → SOR filtering → normal estimation → normal consistency filtering
- Config: `PreprocessingConfig` dataclass (`lidar_defaults()` / `gaussian_defaults()` class methods)
- Key files: `config.py`, `base.py`, `lidarStrategy.py`, `gaussianStrategy.py`, `cli.py`, `file_loader.py`
- Entry point: `run_preprocessing(file_path, config=None)`
- Output: `*_preprocessed.ply`

### Stage 2 — RANSAC (`ransac/`)
- `pipeline.py` — core plane/wall detection + `process_single_storey()` + `PipelineConfig` dataclass. Wall detection is a substantial sub-system within this file (multi-pass + recovery + furniture filters) — see the `wall-detection` SKILL.
- `run.py` — full orchestrator: storey detection (`segmentation/storey_separation.py`) → RANSAC per storey (parallel via `ProcessPoolExecutor`)
- `run_ransac_only.py` — skips storey detection for fast iteration
- `evaluate.py` — post-run RANSAC health grading (used by `run_pipeline.py` as an advisory gate)
- Detects floor, ceiling, walls; uses adaptive thresholding + DBSCAN refinement for parallel surfaces
- Output: per-surface `.ply` files + `*_plane_models.npy` (threshold, dbscan_eps, height_range, wall plane equations)

### Stage 3 — Clustering (`segmentation/clustering.py`)
- DBSCAN clustering on leftover points after RANSAC
- Wall-attached furniture reclamation, PCA-based cluster classification (furniture / door_or_wall / noise / keep_structural)
- Oversized cluster splitting, morphological gap filling on structural planes
- Entry point: `run_clustering(run_folder, base_name, visualize=False)`

### Stage 4 — Region Growing (`segmentation/region_growing.py`)
- 2D grid flood-fill room segmentation using structural envelope minus wall barriers
- Config: `SegmentationConfig` dataclass (`segmentation/config.py`)
- Two wall-barrier modes (`morphological` default, `ransac_lines`) and three room-splitting modes (`bottleneck` default, `watershed`, Voronoi fallback for oversized rooms)
- Entry point: `run_room_segmentation(run_folder, base_name, config=None)`
- Output: `*_rooms.json` + room map PNG

### Orchestrator (`run_pipeline.py`)
- Interactive CLI wrapper around the four stages
- Four quality gates: normal quality (Stage 1), storey-count confirmation (Stage 2), RANSAC health (Stage 3), Voronoi toggle loop (Stage 4)
- Stage modules are **non-interactive by design**; all `questionary` prompts live here so the stages can be driven from notebooks, batch scripts, and tests
- See the `pipeline-orchestration` SKILL for gate semantics, `_infer_base_name` rules, and the WSL image-viewer helper

### Shared file loader (`preprocessing/file_loader.py`)
`load_point_cloud()` dispatcher for `.ply` (Open3D), `.las/.laz` (laspy), `.lcc` (custom XGRIDS binary parser with LOD merging). Also `load_gaussian_cloud()` for opacity-aware loading. Used by all stages.

## Skill Files (load before non-trivial work)

User-scoped SKILLs document every stage and its sub-systems in depth — parameter tables, diagnostic patterns, architecture notes, and cross-stage references. **Read the relevant SKILL before editing a stage; do not rely on assumed library behavior or high-level summaries.**

| SKILL | When to load |
|-------|--------------|
| `preprocessing` | Editing voxel sizes, SOR, normal estimation, consistency filter |
| `file-handling` | Touching `.ply` / `.las` / `.laz` / `.lcc` loading or the LCC binary layout |
| `ransac` | Plane detection, adaptive thresholds, `PipelineConfig`, storey-RANSAC orchestration |
| `storey-detection` | 3D voxel + height-profile storey splitting, `force_single_storey`, `force_split_heights` |
| `wall-detection` | Any of the multi-pass wall passes, recovery mechanisms, or the 6 furniture filters |
| `dbscan-clustering` | Wall reclamation, REST classification, gap fill, `run_clustering` |
| `area-measurement` | Room segmentation, `SegmentationConfig`, Voronoi / bottleneck / watershed modes |
| `pipeline-orchestration` | Editing `run_pipeline.py`, interactive gates, `_infer_base_name`, running a stage manually |

**Routing rule:** for stage-local problems, load only that stage's SKILL first. Expand to adjacent SKILLs only if the root cause may span stages (e.g. "ceiling missing after RANSAC" is often a preprocessing SOR issue — both SKILLs apply).

## Critical Defaults to Know

These defaults have surprised past contributors. Check them before assuming behavior.

- **Room splitting:** `room_split_mode="bottleneck"`, `bottleneck_enabled=True`, `voronoi_enabled=False`. Bottleneck erosion is the active splitter. Voronoi runs only for rooms larger than `oversized_room_m2` (50 m²) **and only when the user toggles it ON via the Stage 4 gate** — the shipped default leaves it OFF.
- **Ceiling-infrastructure removal** in `clustering.py` is currently **dead code** (nested under an always-false condition). HVAC ducts/beams classified as walls by RANSAC are not stripped by this branch. See the `dbscan-clustering` SKILL for details.
- **`run_pipeline.py` line 224** passes `visualize=True` to `run_clustering`, which opens blocking Open3D windows. Patch to `False` for unattended/overnight runs.
- **SOR `std_multiplier < 1.7`** strips ceiling points (ceilings are sparser than walls/floors and get removed first). Do not tune below 1.7. See the `preprocessing` SKILL.
- **Floor loading in Stage 4** is a vstack of `_structural_filled.ply` (preferred) + raw `_floor.ply` within `threshold × 4` — not a single source. See the `area-measurement` SKILL.

## Run Folder Layouts

```
Single-storey: <scan_name>/Run_<timestamp>/
Multi-storey:  <scan_name>/Storey_<N>/Run_<timestamp>/
```

`_infer_base_name(run_folder)` in `run_pipeline.py` derives the filename prefix by globbing `*_floor.ply`; if absent, it falls back to the grandparent directory name (`<grandparent>_storey_<N>` for multi-storey, just `<grandparent>` otherwise). If you change the layout, update `_infer_base_name` in the same commit.

## Key Conventions

- Vertical axis is **auto-detected** at runtime (axis with smallest range) — never assumed to be Z
- `plane_models.npy` is the inter-stage contract between RANSAC and downstream stages (`threshold`, `dbscan_eps`, `height_range`, plane equations)
- File paths in standalone stage scripts are **hardcoded Windows absolute paths** — update per scan. `run_pipeline.py` uses a file picker instead.
- Point clouds are centered to origin early in preprocessing (avoids float precision issues)
- `open3d.PointCloud` is the universal in-memory representation
- Stages are **non-interactive**. All user prompts live in `run_pipeline.py`. Do not add `input()` / `questionary` calls inside `preprocessing/`, `ransac/`, or `segmentation/`.
- Stage coupling is by filesystem, not return values — any stage can be restarted from its input files

## Dependencies

`open3d`, `numpy`, `laspy[lazrs]`, `scipy`, `scikit-learn`, `scikit-image`, `matplotlib`, `questionary` (for `run_pipeline.py`)

## Rules For All Models

- When NOT 100% sure about the problem, ALWAYS ask as many relevant questions as needed until 100% clear
- Before non-trivial changes, read the relevant SKILL file and any code paths it references. If the SKILL is silent on the question, read the actual source before proposing an edit — do not rely on assumed library behavior or memory of similar pipelines
- Check function signatures and dataclass defaults in the repo before citing them; defaults drift

## Rules for Skills reading

When a problem belongs to a specific stage (Preprocessing / RANSAC / DBSCAN Clustering / Area Measurement / Orchestrator), read only that stage's skill file first. Only expand to other skill files if the root cause may span stages.

## Version Control

When commiting code, name the commit meaningfully so that other agents can follow git history to update my work report.

## Self-Confidence

Do not always agree with me when you feel like my idea is not logical when solving problems. You can argue — but base it on the SKILL files, the actual code in this repo, or cited external research, not on assumption. This improves our mutual collaboration and gives us the best functional pipeline at the end.
