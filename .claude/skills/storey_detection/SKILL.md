---
name: storey-detection
description: 3D voxel-based storey separation for indoor point clouds. Load when a building may contain multiple floors and needs to be split before RANSAC, when tuning storey-detection parameters (voxel size, slab dilation, peak clustering), when `detect_storeys_voxel` or `build_storeys_from_hard_splits` is returning wrong counts, or when manual overrides (`force_single_storey`, `force_split_heights`) are being applied. Covers the two-strategy approach (3D empty-space connectivity + height-profile fallback), adaptive voxel sizing, and hard-boundary point assignment.
---

# Storey Detection

## Load this skill when

- A building scan may contain multiple storeys and needs to be split before RANSAC
- Tuning voxel size, slab dilation, or peak clustering parameters
- Debugging wrong storey counts (too few / too many / storey boundaries misplaced)
- Applying manual overrides: `force_single_storey = True` or `force_split_heights = [...]`
- Modifying `segmentation/storey_separation.py` or the storey-related fields on `PipelineConfig`

Parent skill: `ransac` (the RANSAC stage orchestrator which calls storey detection).

## Overview

Detects how many storeys a building has and splits the point cloud so each storey can be processed by RANSAC independently.

- **Module:** `segmentation/storey_separation.py`
- **Called from:** `ransac/run.py` (via the re-import in `ransac/pipeline.py`)
- **Entry point:** `detect_storeys_voxel(pcd, cfg=None)`
- **Manual-split entry point:** `build_storeys_from_hard_splits(pcd, sorted_split_heights)`

Both return a list of `{storey_index, height_min, height_max, pcd}` dicts — one per storey, no point overlap.

## Two-Strategy Approach

### Strategy 1: 3D Empty-Space Connectivity
Works for sealed-box geometries (synthetic data, watertight meshes).

1. **Voxelize** the point cloud into a 3D boolean occupancy grid
2. **Dilate** occupied voxels (26-connectivity, seals diagonal gaps in slabs)
3. **Invert** to get empty space, then find **connected components** (6-connectivity)
4. **Filter** small components (< `min_empty_component_volume_m3`, default 5 m³)
5. **Group** components into storeys by vertical centroid distance (merge if < `min_storey_height`)

The logic: floor/ceiling slabs block vertical connectivity in the voxel grid, so each storey's interior air space becomes a separate connected component.

### Strategy 2: Height Profile (Fallback)
For real-world scans where stairwells, atriums, and scanning gaps break slab continuity.

1. **Compute** a point-density histogram along the vertical axis (bin size = `voxel_size_storey`, the config value — not the adaptively-increased grid voxel size)
2. **Smooth** with Gaussian filter (σ = 0.15 m) to suppress noise
3. **Find peaks** using `scipy.signal.find_peaks` with:
   - height ≥ `min_peak_ratio × max(smoothed)` (default `min_peak_ratio = 0.15`)
   - min distance = `min_slab_separation / bin_size`
   - prominence = `min_peak_height × 0.3`
4. **Cluster peaks** into slab groups using `min_storey_height` as merge distance. Each new peak is compared to the **first** element of the current group (not the last) to prevent chaining — otherwise individually-close peaks across multiple storeys could merge into one giant cluster.
5. **Add envelope boundaries** — if the bottom/top slab is far from the building edge (≥ 50% of `min_storey_height`), add implicit boundaries at the point cloud extents
6. **Classify gaps** between slab groups: "room" (≥ `min_storey_height`) or "slab-pair" (too short)
7. **Find split heights** — an intermediate slab with room-height gaps on BOTH sides is a storey separator. The split goes through the slab at:
   - **Multi-peak slab:** coverage minimum between top/bottom surfaces
   - **Single-peak slab:** peak position

### Which strategy wins

Both paths always run. The 3D path produces a storey count only if `n_components ≥ 2` (otherwise it contributes 0). Selection rule:

- If `n_storeys_3d ≥ 2` AND `n_storeys_3d ≥ n_storeys_profile` → 3D result wins
- Else if any `split_heights` from profile → profile result wins
- Else → single storey

## Voxel Grid Details

### Adaptive Voxel Size

```python
voxel_size = max(voxel_size_cfg, min(mean_spacing * 1.5, min_slab_separation))
```

- Never smaller than `voxel_size_cfg` (default 0.05 m)
- Never larger than `min_slab_separation` (0.30 m)
- Scales with point density to avoid under-sampling

### Adaptive Dilation

If point spacing > 1.5 voxels, dilation iterations are increased to seal gaps:

```python
if spacing_in_voxels > 1.5:
    slab_dilation = max(slab_dilation, int(np.ceil(spacing_in_voxels)))
```

Without this, sparse clouds have leaky slabs and the empty-space method fails.

### Height Profile bin size

The **height profile** always uses `voxel_size_cfg` as its bin size — NOT the adaptively-increased grid voxel size. So profile resolution stays fine regardless of how large the 3D grid had to become.

## Point Assignment

**Hard boundaries, no overlap.** Each point belongs to exactly one storey.

- From 3D connectivity: boundaries placed at midpoint between adjacent storey group height ranges
- From height profile: split heights used directly as boundaries
- Edge storeys extend to the point cloud's global min/max (± 0.01 m)

## Overrides

- `force_single_storey = True` — skip detection entirely. Use when you know the building is single-storey and want to save time.
- `force_split_heights = [2.5, 5.8]` — manual split heights. Uses `build_storeys_from_hard_splits()` which just applies hard height boundaries. Use when auto-detection gives wrong results.

## Config Parameters

All read from `PipelineConfig` (in `ransac/pipeline.py`). `detect_storeys_voxel` uses `getattr(cfg, …, default)` for each field so they are optional:

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `voxel_size_storey` | 0.05 | Base voxel size for 3D grid AND height-profile bin size |
| `min_storey_height` | 1.8 | Minimum gap to count as a storey; also peak-cluster merge distance |
| `min_slab_separation` | 0.30 | Max voxel size cap; also `min_peak_distance / bin_size` |
| `min_empty_component_volume_m3` | 5.0 | Filters small noise components |
| `slab_dilation_voxels` | 1 | Dilation iterations to seal thin slabs (auto-increased for sparse clouds) |
| `force_single_storey` | False | Skip detection entirely |
| `force_split_heights` | None | Manual list of vertical-axis heights to split at |

Fixed-in-code (not in `PipelineConfig`) constants in `detect_slabs_from_profile`:

- `smooth_sigma_m = 0.15` — Gaussian smoothing in meters
- `min_peak_ratio = 0.15` — peaks must reach at least 15% of max smoothed value

## Multi-Storey Pipeline Flow (in `run.py`)

1. Load preprocessed cloud
2. Detect storeys (or apply override)
3. If single storey: run `process_single_storey()` directly
4. If multi-storey:
   - Save each storey as temp PLY
   - Process in parallel via `ProcessPoolExecutor` (workers = `min(n_storeys, cpu_count)`)
   - Each worker loads its storey PLY and runs `process_single_storey()`
   - Clean up temp files
   - Save multi-storey metadata (`_multistorey_meta.npy`)

Set `max_parallel_storeys = 1` to force sequential (useful for debugging a specific storey).

## Troubleshooting

### Symptom: Single-storey detected but building has multiple floors
- **Cause:** Slab peaks clustered together because `min_storey_height` > real floor-to-floor distance. *Solution:* Decrease `min_storey_height` (e.g., to 1.5 for unusually low ceilings). Do not increase it — that makes the problem worse.
- **Cause:** Dilation over-sealing. *Solution:* `slab_dilation_voxels` that's too high merges adjacent slabs. Try `slab_dilation_voxels = 1` and check if sparse-cloud auto-increase is running.
- **Cause:** Profile peaks below `min_peak_ratio = 0.15` threshold. *Solution:* If console shows "< 2 peaks", the slab signal is too weak — probe the height-profile data directly.
- **Workaround:** Use `force_split_heights = [known_floor_levels]` to confirm downstream pipeline works, then iterate on detection.

### Symptom: Too many storeys detected
- **Cause:** Mezzanines or half-levels are legitimately separate. *Solution:* If intentional, accept them. Otherwise increase `min_storey_height`.
- **Cause:** Small noise pockets creating false 3D components. *Solution:* Increase `min_empty_component_volume_m3` (default 5.0 m³).

### Symptom: Grid too large / memory issues
- **Cause:** Very large scans with `voxel_size_cfg = 0.05`. *Solution:* Set `voxel_size_storey = 0.10` or higher. The adaptive formula already caps voxel size at `min_slab_separation`, but can't shrink below the config value.
- **Note:** The height profile fallback is independent of grid resolution and always runs, so even if 3D fails the profile path still produces a result.

### Symptom: Storey detection is slow
- **Cause:** Voxelization + connected component analysis dominate runtime. *Solution:* Larger voxels = faster but less precise. For single-storey buildings set `force_single_storey = True` to skip entirely.

## Academic References

Based on approaches from Nikoohemat et al. (ISPRS 2020) and VOX2BIM+ (2023) for indoor point cloud storey separation.
