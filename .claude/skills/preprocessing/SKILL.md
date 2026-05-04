---
name: preprocessing
description: Point cloud preprocessing for 3D indoor segmentation — loads raw LiDAR (.ply/.las/.laz) and Gaussian Splatting (.lcc) scans and produces a cleaned, centered, voxel-downsampled .ply with oriented normals. Use when the user asks to preprocess, clean, denoise, downsample, center, or estimate normals on a point cloud; when they mention `run_preprocessing`, `PreprocessingConfig`, SOR / statistical outlier removal, normal consistency filtering, adaptive flatness, bilateral normal smoothing, Manhattan snap, or opacity filtering; or when diagnosing missing ceilings / floors / walls before RANSAC.
---

# Preprocessing Stage

## Stage Overview

Takes raw point cloud files and produces cleaned, downsampled clouds with oriented normals. This is the first pipeline stage — everything downstream depends on its output quality.

**Entry point:**
```python
from preprocessing import run_preprocessing
from preprocessing.config import PreprocessingConfig

# Default (strategy auto-selected by file extension)
path = run_preprocessing("scan.lcc")              # or .ply / .las / .laz

# Custom config
cfg = PreprocessingConfig.gaussian_defaults()
cfg.min_opacity = 0.5
path = run_preprocessing("scan.lcc", config=cfg)
```

**Return value:** path to `{name}_preprocessed.ply`, **or `None` if the density pre-check prompt is declined**. Always handle the `None` case — downstream code will crash on a missing path.

**Strategy selection** is automatic by file extension:
- `.ply`, `.las`, `.laz` → `LiDARPreprocessingStrategy` (points sit ON surfaces)
- `.lcc` → `GaussianPreprocessingStrategy` (splat centers float NEAR surfaces, forming a "thick band")

**Format loading details** (LCC binary layout, opacity/flatness encoding, LOD): see `file_handling` skill.

**Config helper:** always instantiate via `PreprocessingConfig.lidar_defaults()` or `PreprocessingConfig.gaussian_defaults()`. The bare `PreprocessingConfig()` dataclass defaults (`voxel_size=0.03`, `std_multiplier=2`, `consistency_threshold=0.2`, `bilateral_smoothing=False`, `manhattan_snap=False`) are intentionally neutral placeholders — **not** tuned for any scan type.

## Processing Pipelines

The strategies print their step numbers as they run so log output maps 1:1 to the code.

### LiDAR Pipeline — `LiDARPreprocessingStrategy`

1. **Load** via `file_loader.load_point_cloud()`
2. **Center** cloud at origin
3. **Voxel downsample** — single pass at `voxel_size`
4. **Statistical outlier removal (SOR)** — `nb_neighbors`, `std_multiplier`
5. **Estimate normals (no orient)** — PCA with hybrid KD-tree search; `orient=False` on this dirty pass. The consistency filter that follows is sign-invariant (`|n·n'|`), so the first orient pass is wasted work and can lock in bad sign-propagation through noisy points.
6. **Normal consistency filter** — remove points whose normals disagree with neighbors
7. **Re-estimate normals on clean cloud** with `orient_normals_consistent_tangent_plane(k=15)` — this is the only orient pass in the LiDAR strategy
8. **Save** `{name}_preprocessed.ply`

### Gaussian Pipeline — `GaussianPreprocessingStrategy`

1. **Load** via `file_loader.load_gaussian_cloud()` → returns `(pcd, opacities, flatness)`
2. **Opacity filter** — drop splats with `opacity < min_opacity` (transparent filler)
3. **Center** cloud at origin + detect vertical axis
4. **Adaptive flatness loop** — see below. SOR and downsampling live **inside** this loop, not as separate steps.
5. **Normal consistency filter** — applied *before* bilateral smoothing so genuinely incoherent points are removed rather than averaged into the consensus (smoothing bad normals into looking valid)
6. **Bilateral normal smoothing** (gated by `bilateral_smoothing`, default True)
7. **Manhattan snap** (gated by `manhattan_snap`, default True — indoor axis-aligned only)
8. **Orient + Save** — `orient_normals_consistent_tangent_plane(k=15)` is called explicitly just before writing `{name}_preprocessed.ply` so downstream sign-sensitive stages see a clean signal.

**If flatness metadata is missing** (older LCC files without the `scale` attribute), step 4 falls back to a fixed pipeline: two-pass voxel downsample → SOR → PCA normals.

**Adaptive flatness loop — what actually happens per iteration** (`_run_single_iteration`):
1. Apply current `flatness_max` filter to splats
2. Two-pass voxel downsample (coarse then fine)
3. Statistical outlier removal
4. PCA normal estimation on the filtered subset (sign orientation deferred to end)
5. Measure `aligned_frac` via `compute_aligned_fraction`

The loop tightens `flatness_max` by `flatness_step` each iteration until `aligned_frac >= target_aligned_frac`, point count falls below `min_point_floor`, or `flatness_max_min` is reached. Reverts to the previous best iteration if the floor is violated.

**`bilateral_smoothing` and `manhattan_snap` are Gaussian-only code paths.** The LiDAR strategy never invokes these helpers — setting the flags on a LiDAR config has no effect.

## Parameter Reference

All parameters live in `preprocessing/config.py` → `PreprocessingConfig` dataclass.

### Voxel Size (`voxel_size`, `coarse_voxel_size`)

| Parameter | LiDAR default | Gaussian default |
|-----------|--------------|-----------------|
| `coarse_voxel_size` | None (single pass) | 0.025 |
| `voxel_size` | 0.05 | 0.05 |

Smaller = more points = slower but more detail. For scans with 20M–200M raw points, `voxel_size` must be ≥ 0.05.

### Statistical Outlier Removal (`nb_neighbors`, `std_multiplier`)

| Parameter | LiDAR default | Gaussian default |
|-----------|--------------|-----------------|
| `nb_neighbors` | 16 | 16 |
| `std_multiplier` | 2.5 | 2.5 |

**CRITICAL: Do NOT set `std_multiplier` below 1.7.** Ceilings are sparser than walls/floors and are the first casualty of over-aggressive SOR. Missing/thin ceilings in RANSAC output = SOR was too tight.

Safe empirical tuning range: 1.7–3.0 for LiDAR, 1.8–2.5 for Gaussian.

**Where SOR runs in each strategy:**
- LiDAR: once, after voxel downsample (step 4 of the LiDAR pipeline above).
- Gaussian: inside every iteration of the adaptive flatness loop (step 3 of `_run_single_iteration`), and again in the no-flatness fallback. There is no separate post-loop SOR pass.

### Normal Estimation (`normal_radius_multiplier`, `normal_max_nn`)

| Parameter | LiDAR default | Gaussian default |
|-----------|--------------|-----------------|
| `normal_radius_multiplier` | 4 | 6 |
| `normal_max_nn` | 16 | 30 |

Search radius = `voxel_size × normal_radius_multiplier`. Gaussian "thick band" needs wider averaging. Bad normals → RANSAC fits wrong planes — verify normals before touching RANSAC params.

### Normal Consistency Filter (`consistency_threshold`)

| Parameter | LiDAR default | Gaussian default |
|-----------|--------------|-----------------|
| `consistency_threshold` | 0.78 | 0.78 |

Removes points whose normals disagree with their neighbors (mean `|n · n_neighbor|` averaged over valid neighbors). Higher = cleaner cloud. Safe empirical tuning: 0.60–0.90 for LiDAR, 0.75–0.92 for Gaussian. Unlike `std_multiplier`, this targets geometric incoherence — safer for sparse surfaces like ceilings.

**Sparse-point guard:** points with fewer than 4 valid neighbors in the search radius get consistency score 0 and are always removed. Increase `normal_radius_multiplier` if you're losing genuine isolated-but-coherent regions.

### Density Pre-check (`density_check_enabled`, `max_point_count`, `max_spatial_density`)

| Parameter | LiDAR default | Gaussian default |
|-----------|--------------|-----------------|
| `density_check_enabled` | True | True |
| `max_point_count` | 30,000,000 | 2,000,000 |
| `max_spatial_density` | None | None |

Runs **before** preprocessing. If raw point count exceeds `max_point_count` (or spatial density exceeds `max_spatial_density` when set), prints a styled warning box and **prompts the user interactively `[y/N]`**. On `N` / EOF / Ctrl+C, `run_preprocessing` returns `None`. 

**Headless / CI usage:** set `density_check_enabled=False` or ensure your point count is below the threshold — an un-answered `input()` will hang or abort.

`max_spatial_density` (pts/m²) is an optional spatial threshold computed from the file's bounding box. Research suggests diminishing returns above ~500 pts/m². Available for LAS/LAZ (from header) and LCC (quick XYZ read) only — returns None for PLY.

### Adaptive Flatness Loop — Gaussian Only

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `target_aligned_frac` | 0.65 | Stop when aligned % reaches this |
| `min_point_floor` | 250,000 | Revert if point count drops below this |
| `flatness_max_initial` | 0.30 | Starting flatness threshold |
| `flatness_max_min` | 0.05 | Minimum flatness threshold (stop tightening) |
| `flatness_step` | 0.05 | How much to tighten each iteration |

Flatness metadata comes from `load_gaussian_cloud()` (see `file_handling` skill). Low flatness = flat/surface-hugging splat. The loop tightens `flatness_max` from `flatness_max_initial` down, re-running filter → downsample → SOR → PCA each iteration, until target is hit or point floor is violated. If no flatness metadata is present, the fallback pipeline is used instead.

### Bilateral Normal Smoothing — Gaussian Only (`bilateral_smoothing`, `bilateral_iterations`, `bilateral_angle_deg`)

| Parameter | Default |
|-----------|---------|
| `bilateral_smoothing` | True (Gaussian only) |
| `bilateral_iterations` | 2 |
| `bilateral_angle_deg` | 20.0 |

For each point, averages normals from neighbors that agree within `bilateral_angle_deg` (sign-invariant). Reduces mid-angle "bathtub" normals. Only replaces a normal if ≥ 3 agreeing neighbors are found — otherwise the original normal is kept. Not invoked by the LiDAR strategy even if the flag is set.

### Manhattan Snap — Gaussian Only (`manhattan_snap`, `manhattan_tolerance_deg`)

| Parameter | Default |
|-----------|---------|
| `manhattan_snap` | True (Gaussian only) |
| `manhattan_tolerance_deg` | 12.0 |

Snaps normals within `tolerance_deg` of pure vertical/horizontal to exact axes. Valid only for axis-aligned indoor scans — **destructive for curved or diagonal walls**. Not invoked by the LiDAR strategy.

### Opacity Filter — Gaussian Only (`min_opacity`)

Default: 0.3. Splats below this are discarded before any downsampling. For opacity encoding details see `file_handling` skill.

## Output Contract

Every strategy produces exactly 1 file in the same directory as the input:

| File | Contents | Used by |
|------|----------|---------|
| `{name}_preprocessed.ply` | Cleaned point cloud with oriented normals | RANSAC (primary input) |

## Normal Quality Evaluator (`preprocessing/evaluate.py`)

Runs automatically at the end of `run.py`. Entry point:

```python
from preprocessing.evaluate import evaluate_normals
evaluate_normals(pcd_path, source_path=raw_file_path)
```

**Always pass `source_path`** (the original raw file) so the correct scan-type thresholds apply. `run.py` does this automatically. Omitting it falls back to LiDAR thresholds.

**What it measures:** `|normal · vertical_axis|` for every point, using constants defined in `preprocessing.base`:
- `VERTICAL_THRESHOLD = 0.15` → values ≤ this are wall-like normals
- `HORIZONTAL_THRESHOLD = 0.85` → values ≥ this are floor/ceiling-like normals
- Values between → mixed / transitional

A good cloud is **bimodal** — tall peaks at both ends, low middle.

### Pass / Warn / Fail Thresholds

| Grade | LiDAR | Gaussian |
|-------|-------|----------|
| PASS  | ≥ 75% | ≥ 65%   |
| WARN  | 60–75% | 55–65% |
| FAIL  | < 60% | < 55%   |

**Plot behavior:** PASS → no histogram, auto-proceeds. WARN/FAIL → interactive histogram shown (blocks on `plt.show()`).

### Observed Baselines (7 clouds)

| Cloud | Type | Aligned | Grade |
|-------|------|---------|-------|
| appartement | LiDAR | 87.6% | PASS |
| app_unfiltered_cut | LiDAR | 83.4% | PASS |
| red_house | LiDAR | 82.9% | PASS |
| map | LiDAR | 73.3% | WARN |
| map | Gaussian | 59.0% | PASS |
| office_bill | Gaussian | 58.1% | PASS |
| karlinger | Gaussian | 53.4% | WARN |

WARN does not mean failure — it means RANSAC may need closer attention.

## Troubleshooting

### Symptom: RANSAC can't find ceiling/floor planes
- **Cause:** SOR too aggressive — ceilings are sparse and get stripped first.
- **Solution:** Verify `std_multiplier` ≥ 1.7. Run `evaluate_normals` — if the amber (floor/ceiling) peak is small, ceilings lost points. Consider raising `consistency_threshold` instead of lowering `std_multiplier`.

### Symptom: `evaluate_normals` shows WARN or FAIL
- **LiDAR, aligned < 60%:** increase `consistency_threshold` to 0.80–0.90. Do **not** lower `std_multiplier`.
- **Gaussian, aligned < 55%:** lower `consistency_threshold` toward 0.75; verify `min_opacity` isn't too aggressive (try 0.2); confirm the adaptive flatness loop reached its target in the logs.
- **WARN:** proceed to RANSAC but watch for missed planes. **FAIL:** re-run preprocessing with adjusted parameters.

### Symptom: Gaussian adaptive flatness loop exits early with low aligned %
- **Cause 1:** `min_point_floor` too high — the loop reverts before reaching target.
- **Cause 2:** No flatness metadata (older LCC file) — loop falls back to fixed pipeline.
- **Solution:** Lower `min_point_floor`, reduce `flatness_max_min`, or check `attrs.lcp` for LCC version.

### Symptom: Bilateral smoothing not helping Gaussian normals
- Increase `bilateral_iterations` to 3. Decrease `bilateral_angle_deg` to 15° (stricter consensus).
- If `manhattan_snap` is ON, verify walls are actually axis-aligned — snap is destructive for diagonal or curved walls.

### Symptom: Too many points after preprocessing, downstream is slow
- Increase `voxel_size`. For large scans (20M+ raw points), 0.05 is the minimum.
- For Gaussian: ensure `coarse_voxel_size` is set for two-pass downsampling.

### Symptom: Cloud looks noisy, RANSAC fitting is unstable
- Increase `consistency_threshold` — safest noise reduction knob.
- Do **not** decrease `std_multiplier` below 1.7.
- Verify correct strategy is selected (log line should read `FORMAT DETECTED: Gaussian Splatting (.lcc)` for `.lcc` inputs).

### Symptom: `run_preprocessing` returns `None`
- **Cause:** Density pre-check prompt was declined, or raised EOF/KeyboardInterrupt (common in headless/CI).
- **Solution:** Set `config.density_check_enabled = False`, raise `max_point_count`, or downsample the input before loading. Downstream callers must null-check the return.

### Symptom: Bilateral / Manhattan flag has no effect on LiDAR
- **Cause:** LiDAR strategy does not invoke these helpers regardless of flag state.
- **Solution:** If you need either transform on a LiDAR cloud, call `preprocessing.base.bilateral_normal_smoothing` or `preprocessing.base.manhattan_snap_normals` manually on the preprocessed cloud.

## Architecture Notes

- **Vertical axis:** `detect_vertical_axis()` in `base.py` — axis with smallest spatial range. Shared by all downstream stages (RANSAC, storey detection, evaluation).
- **Alignment math:** `compute_aligned_fraction()` in `base.py` — single source of truth for `aligned_frac` across preprocessing and evaluation.
- **Centering early:** cloud translated to origin before any processing — avoids float-precision issues at far-from-origin coordinates (common in real-world LAS files).
- **LiDAR normals estimated twice:** once before the consistency filter (to compute it) with `orient=False`, then again on the clean cloud with `orient=True`. Only the second pass calls `orient_normals_consistent_tangent_plane(k=15)` — the first pass skips orientation because the consistency filter is sign-invariant (`|n·n'|`) and orienting a noisy cloud risks locking in bad sign-propagation.
- **Gaussian normals estimated per adaptive iteration:** `orient_normals_consistent_tangent_plane(k=15)` is called **once at the end**, just before save — because `|n · v|` used during the loop is sign-invariant, and orientation is expensive.
- **Inconsistent normal signs** cause RANSAC to split one surface into two. The pre-save orient pass is the guard against that.

## Supporting Helpers

- `preprocessing/cli.py` → `pick_input_file()`: tkinter file-picker with `input()` fallback for headless environments. Returns a validated path with supported extension.
- `preprocessing/density_check.py` → `check_cloud_density(file_path, config)`: standalone pre-check; returns `True` to proceed, `False` to abort. Can be invoked independently of `run_preprocessing`.

