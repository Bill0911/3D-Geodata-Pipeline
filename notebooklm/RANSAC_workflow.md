# RANSAC Stage — Detailed Workflow

> **Purpose of this document:** A study companion for the RANSAC stage of the 3D Geodata Pipeline. It walks through every sub-step that runs between *"a preprocessed point cloud comes in"* and *"a labelled floor / ceiling / walls / rest cloud goes out"*. It is written to be ingested by NotebookLM, so each section is self-contained and uses descriptive headings.

---

## 1. Where RANSAC Sits in the Pipeline

The full pipeline is a sequence of four stages:

1. **Preprocessing** — denoise, downsample, estimate normals, optionally split storeys.
2. **RANSAC (this document)** — segment the cloud into *floor*, *ceiling*, *walls*, and *rest* using multi-plane RANSAC.
3. **DBSCAN clustering** — refine the *rest* into furniture / doors / noise, reclaim missed wall fragments.
4. **Area measurement** — convert the segmented cloud into floor-plan rooms and surface-area numbers.

RANSAC is the geometric backbone. Everything downstream consumes the plane equations and threshold values it produces, via a small contract file (`{base}_plane_models.npy`).

**Inputs**
- A preprocessed point cloud (`.ply`) with normals already estimated.
- A `PipelineConfig` instance.

**Outputs (per storey)**
- Five PLY files (`_floor`, `_ceiling`, `_walls`, `_rest`, `_segmented`).
- One `_plane_models.npy` file containing all plane equations plus the adaptive thresholds the next stages will need.
- A `ransac.log` text file with a full diagnostic trace.

---

## 2. Entry Points and Top-Level Orchestration

There are two ways to invoke the stage. They share the same per-storey core but differ in whether storey detection runs first.

### 2.1 `ransac/run.py` — Full Pipeline

```
main(ply_path, cfg, force_single)
    ├─ detect_storeys_only()          # voxel-based 3D empty-space connectivity
    │     ├─ detect_storeys_voxel()   # automatic
    │     └─ build_storeys_from_hard_splits()  # if user passed force_split_heights
    └─ run_ransac_on_detected()
          ├─ single storey  →  process_single_storey()
          └─ multi storey   →  ProcessPoolExecutor → _storey_worker()
                                          └─ process_single_storey()
```

For multi-storey buildings, each storey is processed in its own subprocess. The number of workers is `max_parallel_storeys` (default = auto). Each worker derives its random seed deterministically from the parent seed so runs are reproducible.

### 2.2 `ransac/run_ransac_only.py` — Single-Storey Fast Path

This is the iteration loop used for parameter tuning and debugging. It skips storey detection entirely, loads the preprocessed PLY, strips the `_preprocessed` suffix, and calls `process_single_storey()` once. Useful when you already know the input is a single floor.

---

## 3. Per-Storey Workflow: `process_single_storey()`

This is the heart of the stage. The next subsections trace it end-to-end.

### 3.1 Initial Setup

1. Open a per-storey log file (`ransac.log`) inside `run_folder`.
2. Estimate the local point spacing using KDTree nearest-neighbour distances. This number drives every adaptive threshold downstream.
3. If the cloud arrives without normals, estimate them now with an adaptive radius. (Preprocessing should already have done this, but the stage is defensive.)

### 3.2 Normal Quality Check and Adaptive `INLIER_NORMAL_ALIGNMENT`

Normal quality varies wildly between LiDAR (clean) and Gaussian-splat scans (noisy). Hard-coding a single normal-alignment threshold breaks the pipeline on either extreme, so the stage measures normal quality first and adapts.

**Procedure:**
1. Take a deterministic 50,000-point subsample.
2. Fit five test planes with RANSAC.
3. For each fitted plane, measure the fraction of inlier *normals* whose direction agrees with the plane's normal.
4. Average those five pass rates.

**Linear interpolation (no cliff edges):**

| Average pass rate | `INLIER_NORMAL_ALIGNMENT` | Interpretation |
|-------------------|---------------------------|----------------|
| ≥ 80 %            | 0.50                      | Good normals (typical LiDAR) |
| 40 – 80 %         | 0.15 – 0.50 (linear)      | Smooth degradation |
| 20 – 40 %         | 0.00 – 0.15 (linear)      | Poor normals |
| < 20 %            | 0.00                      | Effectively disabled — geometry only |

This single global value is reused by every wall pass, every recovery routine, and the spatial-cluster planarity check. Lower alignment = more permissive normal filter = more candidates accepted = more false positives but fewer missed walls.

### 3.3 Roughness Scaling for Gaussian-Splat Data

If normal quality drops below ~65 %, the pipeline assumes the cloud is a Gaussian-splat reconstruction. Splat centres can sit ~5 cm off the underlying surface, which inflates point-to-plane distances. To compensate, `roughness_max` (the planarity filter's tolerance) is scaled upward by 1.0 – 1.8×. Without this, every wall in a noisy splat scan would be rejected as "non-planar".

### 3.4 Vertical Axis Detection

The vertical axis is the axis with the **smallest point range** — automatically detected, never hardcoded as Z. This makes the pipeline robust to scans where the up direction is X or Y.

### 3.5 Height Bounds and Zones

- `HEIGHT_MIN` = 2nd percentile of points along the vertical axis.
- `HEIGHT_MAX` = 98th percentile. (Percentiles, not extremes — robust to outliers.)
- `HEIGHT_RANGE = HEIGHT_MAX − HEIGHT_MIN`.
- **Floor zone** = bottom 10 % of `HEIGHT_RANGE`.
- **Ceiling zone** = top 10 %.
- **Sloped floor / ceiling band** = bottom / top 35 % (used only for genuinely tilted surfaces, like ramps).

### 3.6 Adaptive RANSAC and DBSCAN Thresholds

These two scalars propagate through every later step, including the downstream clustering stage:

```python
# 8-NN distances on the full cloud (sample of 10k points used in the spec)
RANSAC_THRESHOLD = np.min(mean_dist) + np.std(mean_dist)
DBSCAN_EPS       = RANSAC_THRESHOLD * 10
```

`RANSAC_THRESHOLD` is the maximum point-to-plane distance to count as an inlier; it scales with point density. `DBSCAN_EPS` controls cluster granularity. Wall detection uses a slightly looser `DBSCAN_EPS * 1.5` for clustering wall inliers.

### 3.7 Normal-Based Candidate Separation

Before any RANSAC fitting, the cloud is split into four candidate sets according to each point's normal direction (`n_v` is the vertical component of the normal):

| Candidate group | Rule |
|-----------------|------|
| **Floor**       | `n_v > 0.7` AND in floor zone, OR sloped (0.3 – 0.7) in bottom 35 % |
| **Ceiling**     | `n_v > 0.7` AND in ceiling zone, OR sloped (0.3 – 0.7) in top 35 % |
| **Wall**        | `n_v < 0.4` (near-horizontal normal) |
| **Other**       | everything else |

**Why this matters:** RANSAC is a *dominant plane* finder. If you feed it the full cloud, it will sometimes fit a plane to a mix of floor and wall inliers. Pre-separating by normal forces it to look for the right kind of surface in each pass and, more importantly, prevents floor points from being absorbed into a wall plane.

### 3.8 Floor and Ceiling Extraction — `extract_planes()`

Same routine, used twice (once with floor candidates, once with ceiling). Up to 5 floor planes / 8 ceiling planes are extracted.

**Loop, per iteration:**
1. RANSAC plane segmentation on the remaining candidates (3-point seed, distance = `RANSAC_THRESHOLD`).
2. If inlier count < `min_floor_ceiling_points` (default 500) → stop.
3. DBSCAN cluster the inliers; **keep only the largest cluster**.
4. Validate the cluster's median height:
   - First plane → becomes reference.
   - Subsequent planes → accept if median height is within ±0.15 m of the reference, OR if the cluster is spatially connected (≤0.5 m radius) to an already-accepted plane.
   - Otherwise → set aside as a *rejected* plane (these go back into the rest cloud later).
5. Outliers + rejected inliers → next iteration.

**Why DBSCAN refinement?** RANSAC's "largest set of co-planar inliers" can include tables, counters, beds, and benches if they happen to share the floor plane. Spatial clustering separates them; only the dominant connected component survives.

### 3.9 Room-Bounds Refinement

Once floors and ceilings are known the pipeline updates the height range used for wall validation:
- Both floor and ceiling found → use their actual median heights, define `WALL_HEIGHT_RANGE = ceiling_median − floor_median`.
- Only floor → use floor median + percentile ceiling.
- Only ceiling → vice versa.
- Neither → fall back to the percentile bounds.

This refinement is what later height-span ratios (60 / 45 / 35 %) are measured against.

### 3.10 Wall Extraction — `extract_walls()`

The orchestrator for the wall subsystem. Detailed sub-steps in §4 below.

### 3.11 Post-Pipeline Spatial Cluster Recovery

After `extract_walls()` returns, the pipeline tries one more wall recovery pass on `wall_remaining + pcd_other`. These are points that were either rejected during wall detection or never made it into the wall candidate group at all (because their normals were too noisy). Calling `recover_wall_clusters()` again on this combined leftover catches walls whose normals were so bad they were misclassified at the very start.

### 3.12 Post-Recovery Furniture Filters (Re-Run on All Walls)

After the post-pipeline recovery, *all* walls — including those just recovered — are pushed through the furniture filter chain a second time:

1. **Parallel furniture filter.**
2. **Horizontal cap filter.**
3. **Layer-stacking filter** (Fotsing 2024, off by default — `layer_stacking_enabled`).
4. **Ceiling fixture filter.**
5. **Surface roughness filter.**

Each filter is described in §5.

### 3.13 Output and Summary

1. Merge walls into one cloud, paint by category (floor=green, ceiling=yellow, walls=blue, rest=gray).
2. Write the five PLY files.
3. Save `{base}_plane_models.npy` (see §6.2).
4. Return a results dict: `run_folder`, `n_floor`, `n_ceiling`, `n_wall`, `n_rest`, `time_seconds`.

---

## 4. Wall Extraction Subsystem — `extract_walls()`

Wall detection is the most intricate part of the stage. It uses progressively relaxed thresholds across multiple passes, multiple recovery mechanisms, and a stack of furniture filters.

### 4.1 Wall Geometry Criteria

A DBSCAN cluster is classified as a wall only if **all** of these pass:

| Criterion | Requirement | Reasoning |
|-----------|-------------|-----------|
| Height span | ≥ X % of room height (X varies by pass) | Walls are tall |
| Floor or ceiling reach | bottom ≤ floor + 15 %, OR top ≥ ceiling − 15 % | Walls are anchored to floor or ceiling |
| Horizontal width | ≥ `min_wall_width` (0.3 m) | Rejects pipes, columns, posts |
| Planarity | implicit (RANSAC inliers) | Must lie on a fitted plane |

The 15 % margin near floor / ceiling junctions absorbs scanning shadows.

### 4.2 The Three Detection Passes

| Pass | Function | Height span | Method |
|------|----------|-------------|--------|
| 1 — strict | `detect_walls_single_pass()` | 60 % | Standard RANSAC on all wall candidates |
| 2 — medium | `detect_walls_normal_clustered()` | 45 % | Azimuth-binned RANSAC |
| 3 — relaxed | `detect_walls_normal_clustered()` | 35 % | Same, fewer planes per bin |

**Pass 1 — standard RANSAC.** Iteratively fits planes, DBSCAN-clusters each plane's inliers, applies a normal-alignment filter so that inliers whose point-normals disagree with the fitted plane are dropped. After 5 consecutive full rejections, *quarantined* points are returned to the remaining cloud — this breaks deadlocks where RANSAC keeps re-fitting the same bad surface.

**Passes 2 and 3 — normal-clustered.** Standard RANSAC has a known weakness: in a room with one large wall and one small perpendicular wall, RANSAC always fits the large wall first. The small wall's points end up scattered as noise among the large wall's inliers. The fix is to *pre-bin* points by the azimuth angle of their normal (15° bins, opposing normals folded together via `az % π`) and run RANSAC inside each bin separately. Perpendicular walls land in different bins and can be fitted independently. After DBSCAN, `merge_coplanar_clusters()` reunites fragments of the same plane that ended up in adjacent bins (Union-Find over 2 m centroid distance).

### 4.3 Inter-Pass Recovery and L-Wall Sweeps

Between passes, two recovery routines run.

**`recover_wall_points_iterative()`** — reclaims remaining points that should have been on a detected wall:
- Point-to-plane distance < `RANSAC_THRESHOLD * 2`.
- Normal alignment passes.
- Spatial proximity (KDTree) to existing wall points.
- Up to 5 iterations; converges when nothing new is recovered.

**`detect_adjacent_walls()` — L-wall adjacency sweep:**
- For each detected wall, search nearby remaining points whose normals are perpendicular to that wall.
- Run a localised RANSAC inside a small radius (`edge_search_radius` = 0.4 – 0.5 m).
- Verify perpendicularity: `|cos(angle)| < 0.50`.
- Allow narrower walls here: `min_wall_width × 0.5`.

L-wall sweeps are critical for room corners — the joining wall is often partially occluded and would fail the strict pass on its own.

### 4.4 Recovery Mechanisms After All Passes

These run after the three main passes and pick up walls that the passes missed for structural reasons.

#### 4.4.1 Small Wall Recovery — `detect_small_walls()`

Targets partition walls, sliding doors, room dividers — surfaces whose DBSCAN clusters are too small for `min_wall_points`.

Lower point threshold (`small_wall_min_points` = 50) but **stricter** geometry:
- Height span ≥ 45 % (vs the relaxed 35 %).
- Reaches floor OR ceiling.
- Thickness ≤ 0.15 m (real walls are thin; furniture is bulky).
- Width ≥ 0.3 m.
- Uses the same azimuth binning as Passes 2/3.

#### 4.4.2 Spatial Cluster Recovery — `recover_wall_clusters()`

Bypasses RANSAC entirely. Motivation: in azimuth bins with 15 – 22 k points, minority wall surfaces of 200 – 500 points are simply never selected by RANSAC.

**Strategy:**
1. DBSCAN on remaining points → spatially coherent clusters.
2. Fit a plane to each cluster → check planarity with an **adaptive threshold**: linear interpolation between `spatial_cluster_min_planarity_noisy` (0.50) and `spatial_cluster_min_planarity` (0.70) based on `INLIER_NORMAL_ALIGNMENT`. Noisy normals → more permissive planarity.
3. Verify wall criteria: height span, floor / ceiling reach, verticality (`|n_v| < 0.5`), width, thickness ≤ `spatial_cluster_max_thickness`.
4. **Local-ceiling fallback** for floor-reaching walls that fail global height span.

#### 4.4.3 Local Ceiling Reference System — `find_local_ceiling()`

**The problem.** In factories, farmhouses, lofts, and any building with a high main ceiling, sub-room walls only reach a *dropped* local ceiling (e.g., a 2.5 m wall under a 2.8 m drop, in a 5 m-tall space). A global span check sees only 50 % and rejects the wall.

**The probe.**
1. Find non-cluster points within the wall's XY footprint + `local_ceiling_xy_pad` (1.0 m).
2. Restrict to height in `[wall_top − local_ceiling_height_tol, wall_top + tol]` (±0.5 m).
3. Require ≥ `local_ceiling_min_points` (30) horizontal points spanning ≥ `local_ceiling_min_h_spread` (0.5 m) in XY.
4. Return the local ceiling height if found.

**Effect.** The wall's height span is re-validated against `floor → local_ceiling`, using `local_ceiling_span_ratio` (0.60). The 2.5 m wall under a 2.8 m drop now scores 89 % — it passes.

The probe runs in two places: inside `recover_wall_clusters()` during `extract_walls()`, and again in the post-pipeline spatial-cluster recovery.

#### 4.4.4 REST Cluster Wall Extraction — `extract_walls_from_rest_clusters()`

Handles large composite clusters (wall + nearby furniture mixed together) that fail spatial-cluster recovery because their overall planarity is too low. RANSAC is run *inside* each large full-height cluster (≥ 1000 pts) to peel off the planar wall layer; the non-planar remainder stays as furniture. Up to three planes per cluster.

### 4.5 Order of Operations Inside `extract_walls()`

```
Pass 1 (strict)
  → recover_wall_points_iterative
  → detect_adjacent_walls (L-wall, post-pass-1)
Pass 2 (medium, normal-clustered)
  → recover_wall_points_iterative
Pass 3 (relaxed, normal-clustered)
  → recover_wall_points_iterative
  → detect_adjacent_walls (L-wall, final, larger radius)
detect_small_walls
  → recover_wall_points_iterative
recover_wall_clusters
  → recover_wall_points_iterative
extract_walls_from_rest_clusters
  → recover_wall_points_iterative
split_thick_walls            (§5.1)
furniture_extraction         (§5.2)
filter_parallel_furniture    (§5.3)
filter_non_planar_surfaces   (§5.6 — pre-recovery)
recover_wall_points_iterative (final, tighter radius 0.18 × 0.7)
```

The `extract_walls()` function returns `(final_walls, remaining_cloud)`, which `process_single_storey()` then takes through the post-pipeline pass (§3.11) and the second filter run (§3.12).

---

## 5. Furniture Filters

The filters run in a deliberate order: cheap and obvious cases first, so later filters operate on a smaller, harder set.

### 5.1 Thickness Filter — `split_thick_walls()`

Real walls are < 0.25 m thick in a point cloud. Anything thicker is a wall + cabinet composite.
- Find the largest gap in *signed* point-to-plane distances.
- Split into two layers.
- Validate each layer independently — the rejected layer goes back to the remaining cloud.

### 5.2 Wall-Attached Furniture Extraction — `furniture_extraction()`

DBSCAN inside each wall to separate disconnected pieces.
- "Definitely wall" clusters: reach floor / ceiling AND are tall (≥ 50 % height).
- Other clusters: kept as wall fragments if connected (< 0.25 m) and small (< 800 pts); otherwise extracted as furniture.

### 5.3 Parallel Furniture Filter — `filter_parallel_furniture()`

Removes surfaces parallel to and close (0.10 – 1.0 m) to a *taller or wider* wall. Kitchen counters, cabinets, shelves typically sit 0.3 – 0.8 m in front of the wall behind them. Two real parallel walls are usually separated by full room width (> 2 m), so the close-distance test discriminates them.

Two detection modes:
- **Height-based:** wall *i* shorter than wall *j* (span ratio < 0.70).
- **Width-based:** wall *i* narrower than wall *j* (width ratio < 0.50, width < 1.5 m, distance ≥ 0.30 m). Catches floor-to-ceiling wardrobes.

### 5.4 Horizontal Cap Filter — `filter_furniture_by_horizontal_cap()`

Furniture has a horizontal *top* surface; real walls connect upward to the ceiling.
- Only considers walls that don't reach the ceiling.
- Searches the REST cloud for horizontal points (`n_v > 0.6`) near the wall's top edge.
- ≥ 15 such points within 0.30 m → reject as furniture.

### 5.5 Ceiling Fixture Filter — `filter_ceiling_fixtures()`

Removes chandeliers, light rails, ducts.
- **Ceiling fixture:** reaches ceiling but NOT floor, span < 80 % of height.
- **Floating object:** reaches NEITHER floor nor ceiling (people, hanging decorations).

### 5.6 Surface Roughness Filter — `filter_non_planar_surfaces()`

The most fundamental discriminator. Doesn't care about position, height, or context — just asks whether the surface IS a plane.
- Real walls: roughness ≈ 0.01 – 0.02 m (scanner noise only).
- Non-planar objects (people, chandeliers, curved furniture): 0.05 – 0.15 m.
- Threshold: `roughness_max = 0.045` (mean absolute point-to-plane distance), scaled upward for noisy splat data (§3.3).
- Skipped for clusters smaller than `roughness_min_points` (50).

### 5.7 Optional: Layer-Stacking Filter (Fotsing 2024)

Disabled by default (`layer_stacking_enabled = False`). Splits a wall cluster into N vertical layers and checks each layer's presence ratio. Cabinets and counters fail the upper-layer test because they have no points near the ceiling. The filter includes a local-ceiling probe so true sub-room walls aren't falsely rejected.

---

## 6. Configuration Reference and Output Contract

### 6.1 `PipelineConfig` — Key Parameters

| Parameter | Default | Role |
|-----------|---------|------|
| `random_seed` | 35 | Reproducibility |
| `min_floor_ceiling_points` | 500 | Min points for floor / ceiling plane |
| `min_wall_points` | 450 | Min points for wall cluster |
| `wall_height_span_ratio_strict` | 0.60 | Pass 1 height requirement |
| `wall_height_span_ratio_medium` | 0.45 | Pass 2 height requirement |
| `wall_height_span_ratio_relaxed` | 0.35 | Pass 3 height requirement |
| `inlier_normal_alignment` | 0.30 | Base normal alignment (overridden adaptively) |
| `min_wall_width` | 0.30 | Minimum horizontal extent for walls |
| `min_storey_height` | 1.80 | Storey detection minimum |
| `force_single_storey` | False | Skip storey detection |
| `force_split_heights` | None | Manual storey split heights |
| `max_parallel_storeys` | None | Worker count (None = auto) |
| `small_wall_recovery_enabled` | True | Enable partition wall recovery |
| `small_wall_min_points` | 50 | Min cluster for small walls |
| `small_wall_height_span_ratio` | 0.45 | Height requirement for small walls |
| `small_wall_max_thickness` | 0.15 | Walls are thin, furniture is bulky |
| `spatial_cluster_recovery_enabled` | True | Enable DBSCAN-based recovery |
| `spatial_cluster_eps_multiplier` | 5.0 | DBSCAN eps = `RANSAC_THRESHOLD * this` |
| `spatial_cluster_min_planarity` | 0.70 | Inlier ratio for cluster-plane fit |
| `spatial_cluster_max_thickness` | 0.20 | Max thickness for spatial recovery |
| `spatial_cluster_min_planarity_noisy` | 0.50 | Relaxed planarity for noisy normals |
| `local_ceiling_enabled` | True | Detect dropped / sub-room ceilings |
| `local_ceiling_xy_pad` | 1.00 m | XY search padding around wall footprint |
| `local_ceiling_height_tol` | 0.50 m | Search ± this from wall top |
| `local_ceiling_min_points` | 30 | Min points to confirm a local ceiling |
| `local_ceiling_min_h_spread` | 0.50 m | Ceiling must spread ≥ this in XY |
| `local_ceiling_span_ratio` | 0.60 | Wall must span ≥ 60 % of LOCAL height range |
| `roughness_max` | 0.045 m | Max mean point-to-plane distance |
| `roughness_min_points` | 50 | Skip roughness check if fewer |
| `layer_stacking_enabled` | False | Optional Fotsing 2024 cabinet filter |
| `voxel_size_storey` | 0.05 m | Storey-detection voxel size |
| `min_empty_component_volume_m3` | 5.0 | Storey-detection empty-space threshold |

### 6.2 Output Files

Written to `run_folder`:

| File | Contents |
|------|----------|
| `{name}_floor.ply` | Floor points (green) |
| `{name}_ceiling.ply` | Ceiling points (yellow) |
| `{name}_walls.ply` | Wall points (blue) |
| `{name}_rest.ply` | Everything else (gray) |
| `{name}_segmented.ply` | All combined with category colours |
| `{name}_plane_models.npy` | Inter-stage contract — see below |
| `ransac.log` | Diagnostic trace |

### 6.3 `plane_models.npy` Structure

Pickled Python `dict`:

```python
{
    'floor_planes':   [(plane_eq, n_points), ...],
    'ceiling_planes': [(plane_eq, n_points), ...],
    'wall_planes':    [(plane_eq, n_points), ...],
    'threshold':       RANSAC_THRESHOLD,    # used by clustering stage
    'dbscan_eps':      DBSCAN_EPS,          # used by clustering stage
    'height_range':    WALL_HEIGHT_RANGE    # used by clustering stage
}
```

Each `plane_eq` is a 4-tuple `(a, b, c, d)` of the plane equation `a x + b y + c z + d = 0`. This file is the single contract between RANSAC and the downstream clustering / region-growing / area-measurement stages.

---

## 7. Evaluation — `ransac/evaluate.py`

After a run, `evaluate_ransac(run_folder, base_name)` grades the output and produces a health dashboard.

**Metrics computed:**
- Point counts per category (`n_floor`, `n_ceiling`, `n_wall`, `n_rest`).
- `n_total`, `rest_ratio = n_rest / n_total`.
- `height_range`, `n_wall_planes`.

**Grade logic:**

| Grade | Triggers |
|-------|----------|
| **FAIL** | No walls, OR no floor, OR `height_range < 1.5 m` |
| **WARN** | `n_wall_planes < 3`, OR no ceiling, OR `rest_ratio > 70 %`, OR `height_range > 6 m` |
| **PASS** | All checks clear |

WARN / FAIL runs additionally render a two-panel figure: a stacked horizontal bar of category percentages on the left, and a checklist of health indicators on the right. The result dict has `{'grade', 'metrics', 'issues'}`.

---

## 8. Diagnostic Patterns

A short field guide for common failure modes.

### 8.1 RANSAC Finds Too Few Walls

- Check normal quality. If `INLIER_NORMAL_ALIGNMENT` collapses to 0.0 or 0.2, normals are bad — fix this in *preprocessing*, not in RANSAC.
- If wall *candidates* are too few in the log, the normal-based separation is misclassifying walls into "other". Again, preprocessing normals.
- Don't be alarmed if Pass 1 finds zero walls. The multi-pass system is designed so that later passes can still recover them.

### 8.2 Furniture Classified as a Wall

- Five furniture filters run after detection. Walk the chain in order:
- **Thickness filter**: composite > 0.25 m thick should be split.
- **Parallel filter**: cabinets 0.3 – 0.8 m in front of a larger wall are caught here.
- **Horizontal cap filter**: furniture with a top surface in REST is caught here.
- **Roughness filter**: a real wall's roughness should be 0.01 – 0.02 m. If a furniture item has roughness > 0.045 it should be removed; if it's borderline, the item logs a warning.

### 8.3 A Real Wall Gets Removed by a Filter

- **Parallel filter:** only triggers when there's a taller / wider parallel surface within 1 m. A wall between two rooms can occasionally trip this; tune `max_distance` and `min_distance`.
- **Cap filter:** only triggers for walls that don't reach the ceiling. If a wall *should* reach the ceiling but doesn't, the issue is upstream in preprocessing or RANSAC thresholds.
- **Roughness filter:** if a real wall has roughness > 0.045, preprocessing has produced too much noise on it — investigate the consistency threshold.

### 8.4 One Wall Splits Into Many Fragments

- `DBSCAN_EPS` may be too small because the cloud is unusually dense. Check the threshold the stage logged.
- `merge_coplanar_clusters()` is supposed to reunite fragments on the same plane (Union-Find, 2 m centroid distance) — if it isn't, the fragments are not co-planar enough.

### 8.5 Sub-Room Wall Under a Dropped Ceiling Not Detected

- Confirm `local_ceiling_enabled = True`.
- The wall must reach the floor — `find_local_ceiling()` only fires for floor-grounded walls that fail the global height-span check.
- Check that the dropped ceiling has ≥ 30 scan points and ≥ 0.5 m horizontal spread near the wall's top edge.
- If the dropped ceiling is more than 0.5 m above the wall top, raise `local_ceiling_height_tol`.
- If nearby ceiling points lie outside the wall's XY footprint, raise `local_ceiling_xy_pad`.

### 8.6 Recovery Is Pulling Furniture Onto Walls

- Recovery uses a 0.18 m spatial-proximity radius; final recovery uses 0.18 × 0.7 ≈ 0.126 m. Furniture within 18 cm of a wall surface can be absorbed.
- The post-recovery furniture filters (parallel, cap, ceiling fixture, roughness) are intentionally designed to clean this up. If they aren't, walk down the filter chain and find the one that should have caught it.

### 8.7 Multi-Storey Runs Take Too Long

- Storeys are processed in parallel by default with `ProcessPoolExecutor`.
- Set `max_parallel_storeys = 1` to run sequentially while debugging.
- Each storey is saved as a temp PLY, loaded by its worker, then cleaned up.

---

## 9. End-to-End Walkthrough — One Storey, One Picture

To pull everything together, here is the complete sequence of steps for a single preprocessed cloud:

1. **Open log** + estimate point spacing.
2. **Estimate normals** (if missing).
3. **Normal quality check** → derive `INLIER_NORMAL_ALIGNMENT`.
4. **Roughness scaling** for noisy splat data if needed.
5. **Detect vertical axis** as the smallest-range axis.
6. **Compute height percentiles + zones**.
7. **Compute `RANSAC_THRESHOLD` and `DBSCAN_EPS`** from local KDTree spacing.
8. **Split into floor / ceiling / wall / other candidates** by normal direction.
9. **`extract_planes()` for floor** (max 5 planes, height + connectivity validation).
10. **`extract_planes()` for ceiling** (max 8 planes).
11. **Refine room bounds** using actual floor / ceiling medians.
12. **`extract_walls()`:** Pass 1 → recovery → L-walls → Pass 2 → recovery → Pass 3 → recovery → L-walls → small-wall recovery → spatial-cluster recovery → REST-cluster extraction → thickness split → furniture extraction → parallel filter → roughness filter → final recovery.
13. **Post-pipeline spatial-cluster recovery** on `wall_remaining + pcd_other`.
14. **Re-run filter chain** on all walls (including newly recovered).
15. **Paint, save five PLYs** + `plane_models.npy` + `ransac.log`.
16. **Return summary dict** to the orchestrator.

The output is a clean, four-category cloud + a tiny pickled file that the rest of the pipeline trusts as ground truth.

---

## 10. Suggested Study Order for NotebookLM

If you want to ask NotebookLM questions in a sensible order, work through this document in this sequence:

1. §1 (where the stage sits) and §2 (entry points) — the big picture.
2. §3 (per-storey workflow) — the sequential spine.
3. §6.1 (the config table) — every knob the stage exposes.
4. §4 (wall extraction) — the most complex sub-stage.
5. §5 (furniture filters) — how false positives are removed.
6. §6.2 – §6.3 (output contract) — what downstream stages consume.
7. §7 (evaluation) — how to grade a run.
8. §8 (diagnostics) — how to debug when it goes wrong.
9. §9 (end-to-end walkthrough) — final review.

A useful prompt for NotebookLM after ingestion: *"Walk me through what happens between Pass 1 and Pass 2 of wall extraction, and why the order of recovery + L-wall sweep matters."*
