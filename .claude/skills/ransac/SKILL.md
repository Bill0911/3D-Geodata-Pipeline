---
name: ransac
description: RANSAC plane detection stage for indoor point clouds — segments a preprocessed cloud into floor, ceiling, walls, and rest. Load when running plane fitting, floor/ceiling extraction, wall detection, adaptive threshold selection, multi-storey orchestration, or when interpreting RANSAC outputs (plane_models.npy, health check grades). Covers PipelineConfig, adaptive normal alignment, normal-based candidate separation, and the downstream file contract consumed by clustering and region growing.
---

# RANSAC Stage

## Load this skill when

- Running plane detection on a preprocessed point cloud (`.ply` with normals)
- Tuning RANSAC thresholds or wall-detection parameters via `PipelineConfig`
- Debugging wall capture, floor/ceiling misdetection, or REST ratio issues
- Reading or regenerating `*_plane_models.npy` (the contract for clustering/region-growing stages)
- Interpreting the post-run `evaluate_ransac()` health grade (PASS / WARN / FAIL)
- Adding or changing behavior inside `pipeline.py`, `run.py`, or `evaluate.py`

Sub-skills: see `storey-detection` for voxel-based storey splitting and `wall-detection` for the multi-pass wall subsystem.

## Stage Overview

Takes a preprocessed point cloud (with normals) and segments it into **floor**, **ceiling**, **walls**, and **rest** (furniture / unclassified) categories using multi-plane RANSAC.

**Entry point:** `process_single_storey(pcd, run_folder, base_name, storey_label="")` — defined in `ransac/pipeline.py`.

**Config:** `PipelineConfig` dataclass, also in `ransac/pipeline.py` (NOT in `config.py`; `config.py` belongs to the region-growing / area-measurement stage).

**Runners:**
- `ransac/run.py` — full pipeline: storey detection + RANSAC per storey (parallel across storeys via `ProcessPoolExecutor`). Public helpers: `detect_storeys_only(ply_path, cfg, force_single)` and `run_ransac_on_detected(detection, cfg)` support "storey-detection-only" and "RANSAC-only" workflows from inside the same module.
- `ransac/run_ransac_only.py` — standalone fast-iteration runner. Skips storey detection entirely and calls `process_single_storey(pcd, run_folder, base_name, "")` directly. Edit the hardcoded `file_path` at the top, point it at a preprocessed `.ply`, and run. Useful when tuning RANSAC parameters on a single-storey cloud without paying for storey detection each iteration.

## Adaptive Threshold Computation

Thresholds are derived from the cloud's local spacing — no manual tuning needed for most scans.

```python
# Sample 10k points, compute k=8 nearest-neighbor distances
mean_dist = np.mean(spacing_dists[:, 1:], axis=0)  # per-column means
RANSAC_THRESHOLD = np.min(mean_dist) + np.std(mean_dist)
DBSCAN_EPS       = RANSAC_THRESHOLD * 10
```

These two values propagate through the entire pipeline. `RANSAC_THRESHOLD` controls plane-fit tolerance. `DBSCAN_EPS` controls spatial clustering granularity. The call to `extract_walls()` from `process_single_storey` passes `DBSCAN_EPS * 1.5` — slightly looser for walls than floor/ceiling.

Both values are persisted in `*_plane_models.npy` and reused verbatim by the downstream clustering stage.

## Normal Quality Check & Adaptive Alignment

Before running RANSAC, the pipeline fits 5 planes on a 50k-point subsample and measures what fraction of inlier normals align with each fitted plane:

| Avg pass rate | `INLIER_NORMAL_ALIGNMENT` | Meaning |
|---------------|---------------------------|---------|
| ≥ 80%         | 0.50                     | Good normals (typical LiDAR) |
| 40–80%        | 0.15 → 0.50 (linear)     | Smooth degradation |
| 20–40%        | 0.00 → 0.15 (linear)     | Poor normals |
| < 20%         | 0.0                      | Effectively disabled |

Linear interpolation avoids cliff-edge behavior changes near boundaries. This global value is used by all wall passes and recovery mechanisms. Lower alignment = more permissive normal filtering = more false positives but fewer missed walls.

### Adaptive Roughness Scaling (Gaussian-splat / noisy-normal data)

When `avg_pass < 0.65`, `config.roughness_max` is automatically scaled up:

```python
roughness_scale = 1.0 + 0.8 * (1.0 - avg_pass / 0.65)
config.roughness_max = round(old_roughness * roughness_scale, 4)
```

Gaussian-splat centers float ~5 cm from true surfaces, so wall roughness is inherently higher than LiDAR. Scale reaches ~1.55× at 41% pass rate and ~1.80× at 20%.

## Vertical Axis & Height Bounds

- **Vertical axis** = axis with smallest point range (auto-detected, not hardcoded Z)
- **HEIGHT_MIN/MAX** = 2nd / 98th percentile of heights (robust to outliers)
- **Floor zone** = bottom 10% of height range
- **Ceiling zone** = top 10% of height range
- **Sloped zones** for |n_v| in [0.3, 0.7]: included as floor candidates in bottom 35%, as ceiling candidates in top 35%

## Normal-Based Candidate Separation

Points are split into 4 groups *before* RANSAC, using each normal's vertical component:

| Group | Condition |
|-------|-----------|
| Floor candidates | `|n_v| > 0.7` AND in floor zone, OR sloped (0.3–0.7) in bottom 35% |
| Ceiling candidates | `|n_v| > 0.7` AND in ceiling zone, OR sloped (0.3–0.7) in top 35% |
| Wall candidates | `|n_v| < 0.4` (near-horizontal normals only) |
| Other | everything else — notably the 0.4–0.7 band outside the sloped zones |

This separation prevents RANSAC from fitting walls to floor points or vice versa. Points in the "other" bucket can still be recovered later by post-pipeline spatial cluster recovery.

## Floor / Ceiling Extraction

`extract_planes()` detects horizontal planes with:

- **Height validation:** subsequent planes must be within ±0.15 m of the first plane's median height, OR spatially connected (within 0.5 m) to an accepted plane
- **DBSCAN refinement:** after RANSAC, inliers are clustered; only the largest cluster is kept. This prevents tables / counters at similar heights from merging into the floor
- **Rejected planes:** surfaces at wrong heights are returned separately and fed back into REST later

Floor: max 5 planes. Ceiling: max 8 planes. Both use `min_floor_ceiling_points = 500` by default.

## Wall Extraction Overview

`extract_walls()` is the orchestrator. It ONLY runs these stages — all post-pipeline filters (horizontal cap, ceiling fixture, second parallel furniture, second roughness) run later in `process_single_storey`, not inside `extract_walls`.

Inside `extract_walls()`:

1. **Pass 1** — standard RANSAC, strict height (60%)
2. **First recovery** + L-wall adjacency sweep (`edge_search_radius = 0.40`)
3. **Pass 2** — normal-clustered by azimuth, medium height (45%)
4. **Second recovery**
5. **Pass 3** — normal-clustered, relaxed height (35%)
6. **Third recovery** + final L-wall adjacency sweep (`edge_search_radius = 0.50`)
7. **Small wall recovery** (partition walls, lower point threshold)
8. **Spatial cluster recovery** (DBSCAN → planarity, bypasses RANSAC) + recovery
9. **REST cluster wall extraction** — RANSAC within large full-height clusters (`≥ 1000 pts`, up to 3 planes per cluster, `height_span_ratio = 0.45`, `max_thickness = 0.20`) + recovery
10. **Thickness filter** — split wall+cabinet composites
11. **Furniture extraction** — DBSCAN within each wall
12. **Parallel furniture filter**
13. **Surface roughness filter (pre-recovery)**
14. **Final recovery** (tighter radius = `spatial_proximity_radius * 0.7`, max 3 iterations)

See `wall-detection` skill for detailed knowledge of each pass, filter, and recovery mechanism.

After `extract_walls` returns, `process_single_storey` runs:

**Post-pipeline spatial cluster recovery** on `wall_remaining + pcd_other`:
- Calls `recover_wall_clusters()` a second time
- Catches walls whose normals were too noisy to qualify as wall candidates initially
- Also re-triggers `find_local_ceiling()` for sub-room walls

**Post-recovery filters** then run on ALL walls (including post-recovered ones):

- A. Parallel furniture filter (re-run)
- B. Horizontal cap filter
- C. Ceiling fixture filter
- D. Surface roughness filter (re-run)

## PipelineConfig Parameters

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `random_seed` | 35 | Reproducibility |
| `min_floor_ceiling_points` | 500 | Min points for floor / ceiling plane |
| `min_wall_points` | 450 | Min points for wall cluster |
| `wall_height_span_ratio_strict` | 0.60 | Pass 1 height requirement |
| `wall_height_span_ratio_medium` | 0.45 | Pass 2 height requirement |
| `wall_height_span_ratio_relaxed` | 0.35 | Pass 3 height requirement |
| `inlier_normal_alignment` | 0.3 | Base normal alignment (overridden adaptively at runtime) |
| `min_wall_width` | 0.3 | Minimum horizontal extent for walls |
| `min_storey_height` | 1.8 | Storey detection minimum |
| `min_slab_separation` | 0.30 | Max voxel size cap for storey detection |
| `force_single_storey` | False | Skip storey detection |
| `force_split_heights` | None | Manual storey split heights |
| `max_parallel_storeys` | None | Worker count (None = auto = min(n_storeys, cpu_count)) |
| **Small wall recovery** | | |
| `small_wall_recovery_enabled` | True | Enable partition-wall recovery |
| `small_wall_min_points` | 50 | Min cluster size for small walls |
| `small_wall_height_span_ratio` | 0.45 | Height requirement for small walls |
| `small_wall_max_thickness` | 0.15 | Walls are thin; furniture is bulky |
| **Spatial cluster recovery** | | |
| `spatial_cluster_recovery_enabled` | True | Enable DBSCAN-based recovery |
| `spatial_cluster_eps_multiplier` | 5.0 | DBSCAN eps = threshold × this |
| `spatial_cluster_min_planarity` | 0.70 | Inlier ratio for cluster-plane fit |
| `spatial_cluster_min_planarity_noisy` | 0.50 | Relaxed planarity for noisy normals |
| `spatial_cluster_max_thickness` | 0.20 | Max thickness for spatial recovery |
| **Local ceiling reference** | | |
| `local_ceiling_enabled` | True | Detect dropped ceilings for sub-room walls |
| `local_ceiling_xy_pad` | 1.0 | XY padding around wall footprint (m) |
| `local_ceiling_height_tol` | 0.5 | Search ±this from wall top (m) |
| `local_ceiling_min_points` | 30 | Min points to confirm a local ceiling |
| `local_ceiling_min_h_spread` | 0.5 | Ceiling must spread ≥ this horizontally |
| `local_ceiling_span_ratio` | 0.60 | Wall must span ≥ 60% of LOCAL height |
| **Surface roughness** | | |
| `roughness_max` | 0.045 | Mean |point-to-plane| threshold (auto-scaled if normals noisy) |
| `roughness_min_points` | 50 | Skip roughness check if fewer points |
| **3D voxel storey detection** | | |
| `voxel_size_storey` | 0.05 | Base voxel size (m) |
| `min_empty_component_volume_m3` | 5.0 | Filters noise in empty space |
| `slab_dilation_voxels` | 1 | Dilation iterations to seal thin slabs |

## Output Contract

Files saved to `run_folder`:

| File | Contents |
|------|----------|
| `{name}_floor.ply` | Floor points (green) |
| `{name}_ceiling.ply` | Ceiling points (yellow) |
| `{name}_walls.ply` | Wall points (blue) |
| `{name}_rest.ply` | Everything else (gray) |
| `{name}_segmented.ply` | All four combined with colors |
| `{name}_plane_models.npy` | Critical inter-stage contract (see below) |

For multi-storey runs, `{base_name}_multistorey_meta.npy` is also written at the cloud-folder level.

### `plane_models.npy` structure (pickled dict)

```python
{
    'floor_planes':   [(plane_eq, n_points), ...],
    'ceiling_planes': [(plane_eq, n_points), ...],
    'wall_planes':    [(plane_eq, n_points), ...],
    'threshold':     RANSAC_THRESHOLD,  # used by clustering stage
    'dbscan_eps':    DBSCAN_EPS,        # used by clustering stage
    'height_range':  WALL_HEIGHT_RANGE  # used by clustering stage
}
```

This file is the critical contract between RANSAC and downstream stages. `threshold` and `dbscan_eps` are reused verbatim — never recompute them downstream.

## Health Check (`evaluate_ransac`)

After RANSAC runs, `evaluate.py` provides an automatic quality grader. Called via `evaluate_ransac(run_folder, base_name)` — reads the saved `.ply` files plus `plane_models.npy` and returns `{grade, metrics, issues}`.

Grades are determined by fixed threshold predicates:

| Grade | Condition |
|-------|-----------|
| **FAIL** | `n_wall == 0` OR `n_floor == 0` OR `height_range < 1.5` m |
| **WARN** | 0 < wall_planes < 3, OR walls exist but 0 wall_planes saved, OR `n_ceiling == 0`, OR `rest_ratio > 0.70`, OR `height_range > 6.0` m |
| **PASS** | None of the above |
| **SKIP** | `plane_models.npy` not found |

On WARN / FAIL, a two-panel matplotlib chart is shown (stacked bar of floor/ceiling/walls/rest + indicator table). It blocks until the user closes the window — useful for interactive tuning but keep in mind this is **not headless-safe**.

## Troubleshooting

### Symptom: RANSAC finds too few walls
- **Cause:** Poor normals → `INLIER_NORMAL_ALIGNMENT` dropped to 0.0–0.15. *Solution:* Fix upstream — check preprocessing normal estimation (see `preprocessing` skill).
- **Cause:** Wall candidates too few — printed in output. Many real-wall points classified as "other" means vertical-component thresholds aren't matching the data. *Solution:* Inspect normal-vertical-component histogram; may indicate mis-oriented normals.
- **Cause:** All passes legitimately found few walls. *Solution:* The multi-pass system is designed to catch progressively harder walls. Pass 2 and 3 still run even if Pass 1 returns 0.

### Symptom: Furniture classified as walls
- **Cause:** Post-recovery filters aren't matching. *Solution:* Check `roughness_max` (real walls have ~0.01–0.02 m roughness); verify horizontal-cap filter has REST points to search; confirm parallel-furniture filter has a larger wall nearby.
- **Cause:** Noisy-normal data → `roughness_max` auto-scaled up. *Solution:* The adaptive scaling is logged in console output ("ROUGHNESS_MAX scaled …"). If too permissive, set `roughness_max` explicitly lower in `PipelineConfig`.

### Symptom: Wall points split into too many separate walls
- **Cause:** DBSCAN eps too small. *Solution:* `merge_coplanar_clusters()` inside passes 2/3 should merge fragments on the same plane (Union-Find, 2 m centroid distance). If it's not triggering, check the adaptive threshold — an unusually dense cloud can produce very small DBSCAN_EPS.

### Symptom: Multi-storey runs take too long
- **Cause:** Parallel overhead. *Solution:* `max_parallel_storeys = 1` for sequential (debugging). Each storey is saved as temp PLY, loaded in worker process, then cleaned up.
- **Cause:** False multi-storey detection. *Solution:* Use `force_single_storey = True` or `force_split_heights = [...]` override.

### Symptom: Health check returns FAIL / WARN and blocks
- **Cause:** `_show_health_chart()` uses `plt.show()` which blocks in interactive backends. *Solution:* In headless CI, switch matplotlib to `Agg` backend before calling `evaluate_ransac`, or short-circuit to `grade == "PASS"` path.

## Architecture Notes

- `pipeline.py` exposes module-level globals (`RANDOM_SEED`, `INLIER_NORMAL_ALIGNMENT`, `MIN_WALL_WIDTH`, `VERTICAL_AXIS`) that are mutated per-storey. In parallel mode each worker process holds its own copy — mutations are process-local and safe.
- `process_single_storey` uses `dataclasses.replace(CONFIG)` to create a local, mutable copy of the config so roughness auto-scaling doesn't pollute the shared global.
- Storey-separation functions are defined in `segmentation/storey_separation.py` and re-imported at the bottom of `pipeline.py` for backwards compatibility (see `storey-detection` skill).
- The output contract is the only inter-stage coupling — downstream stages never read `pipeline.py` directly.
