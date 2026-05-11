---
name: dbscan-clustering
description: DBSCAN clustering stage for indoor point-cloud segmentation — wall reclamation (door-panel removal, furniture re-capture), PCA-based cluster classification (furniture vs door/wall vs noise), oversized-cluster refinement, and morphological gap filling on structural surfaces. Load this skill when touching `clustering.py`, debugging why doors/furniture/people are mis-classified, tuning DBSCAN eps or PCA thresholds, investigating gap-fill artifacts, or understanding what produces `_structural_filled.ply` (the hand-off into the area-measurement stage). Reads `_floor.ply`, `_ceiling.ply`, `_walls.ply`, `_rest.ply`, `_plane_models.npy` from RANSAC.
---

# DBSCAN Clustering Stage

## Load this skill when

- Editing or debugging `segmentation/clustering.py`
- A door panel is being kept as wall, or a wall is being reclaimed as furniture
- Real furniture survives classification (ends up in `_structural_clean.ply`)
- Gap fill creates points in wrong locations or doesn't fill holes left by furniture
- A cluster that should be one object gets split, or two objects get merged
- Tuning `CLUSTERING_EPS`, `MIN_CLUSTER_POINTS`, PCA thresholds, wall-proximity distances, or oversized-split parameters
- You need to understand what `_structural_filled.ply` contains before the area-measurement stage consumes it

## Stage Overview

Consumes RANSAC output and performs three phases in order:
1. **Wall reclamation** — re-examines wall clusters to remove door panels and reclaim furniture that RANSAC's filters missed
2. **REST clustering & classification** — DBSCAN on REST points, then PCA-based classification of each cluster as furniture / door_or_wall / noise
3. **Gap filling** — morphological infill on each planar structural surface to close holes left by removed furniture

**Entry point:** `run_clustering(run_folder, base_name, visualize=True)` in `segmentation/clustering.py`
**Called from:** `run_pipeline.py` after the RANSAC Health Check passes
**Standalone:** the `if __name__ == "__main__":` block (line 1343) runs on hardcoded Windows paths — for debugging only, not used in production

**Required inputs** (all produced by RANSAC):
- `{base_name}_rest.ply` — required
- `{base_name}_floor.ply` — required
- `{base_name}_plane_models.npy` — required (provides `threshold`, `dbscan_eps`, `height_range`, `wall_planes`)
- `{base_name}_ceiling.ply` — graceful fallback (empty cloud + warning)
- `{base_name}_walls.ply` — graceful fallback (empty cloud + warning)

**Inter-stage contract:** `plane_models.npy` is the only config surface between RANSAC and clustering. If you change it in RANSAC (see `ransac` skill), verify this stage still reads the keys it needs.

## Phase 0: Wall Reclamation

Before clustering REST, walls are re-clustered at tighter eps to catch door panels and furniture that got absorbed into `_walls.ply`.

### DBSCAN on Walls
`wall_cluster_eps = DBSCAN_EPS * 0.5` (half of what RANSAC used). For each resulting cluster:

**Keep as wall if** (`is_wall = tall_enough AND reaches_floor`):
- Height span ≥ 30% of room height (`WALL_RECLAIM_HEIGHT_RATIO = 0.30`), AND
- Reaches floor: bottom ≤ `HEIGHT_MIN + HEIGHT_RANGE * 0.20`

**Remove as door panel** (only checked inside `is_wall`):
- Tall enough: h_span ≥ 55% room height (`DOOR_MIN_HEIGHT_RATIO = 0.55`), AND
- Narrow: `max(hs0, hs1) ≤ 1.5 m` (`DOOR_MAX_HORIZ_SPAN_M`), AND
- Small footprint: `footprint ≤ 0.50 m²` (`DOOR_MAX_FOOTPRINT_M2`)
- A typical door leaf: 0.6–1.0 m wide × 0.03–0.10 m deep → ~0.03–0.10 m²
- Saved to `_doors_removed.ply`

**Filter A — partial-height wall-attached furniture** (clustering.py ≈ 688–717):
A cluster that *did* pass `is_wall` (touches floor, tall enough) is reclaimed as furniture if its top sits well below the ceiling:
- `is_partial_height = (not reaches_ceiling) AND (gap_to_ceiling > FURNITURE_MIN_CEILING_GAP)`
- `gap_to_ceiling = (HEIGHT_MIN + HEIGHT_RANGE) - cluster_h_max`
- `FURNITURE_MIN_CEILING_GAP = 0.40 m` (clustering.py:57)
- Catches counter-backs (~0.9 m), lower/mid cabinets, half-height room dividers — anything that "looks wall-like from the floor up" but doesn't reach the ceiling.
- Reclaimed clusters are added to `reclaim_as_furniture_indices` and concatenated into REST so Phase 1 can reclassify them.
- Console emits `[Filter A] Reclaimed N partial-height cluster(s)…`.

> **⚠ DEAD-CODE STATUS — ceiling-infrastructure branch**
> A real `elif is_ceiling_infra:` arm now exists (lines 704–710) and would write `_ceiling_infra_removed.ply` — *if* it ever fired. But the predicate `ceiling_only = reaches_ceiling AND not reaches_floor` lives **inside** the `if is_wall:` block, and `is_wall` already requires `reaches_floor=True`. So `ceiling_only` is structurally always `False` and the elif still never executes. The path is wired up but unreachable. To catch HVAC ducts / beams, the check (and `is_ceiling_infra` decision) must be moved **outside** the `if is_wall:` block — `is_wall` and `is_ceiling_infra` are mutually exclusive by construction, not alternatives within the same if.

**Silently reclaimed as furniture** (not well-advertised in the console output):
- Wall DBSCAN clusters with fewer than 20 points
- Wall DBSCAN noise (points with label `-1`)
- Any cluster that fails `is_wall`
- Reclaimed points are concatenated back into REST before Phase 1

**Safety fallback** (lines 699–702): if ALL wall clusters fail `is_wall` (nothing left in `keep_as_wall_indices`), the code reverts every removal in Phase 0 — this prevents a single bad run from deleting the entire wall set.

## Phase 1: DBSCAN Clustering & Classification

### Vertical axis & height bounds
Vertical axis is determined dynamically: whichever of X/Y/Z has the smallest range across all structural points (floor + ceiling + walls + REST).

`HEIGHT_MIN` / `HEIGHT_MAX` are 2nd / 98th percentile of that axis (not min/max — percentiles guard against outlier points), and `HEIGHT_RANGE = plane_data['height_range']` (carried forward from RANSAC).

### DBSCAN Parameters

| Constant | Value | Purpose |
|----------|-------|---------|
| `CLUSTERING_EPS` | `min(RANSAC_THRESHOLD * 5, 0.06)` | Derived from RANSAC's point-spacing estimate; capped to prevent over-merging |
| `CLUSTERING_MIN_POINTS` | 5 | DBSCAN core-point min |
| `MIN_CLUSTER_POINTS` | 200 | Clusters below this → demoted to noise |

### Oversized Cluster Splitting
After initial DBSCAN, clusters that are too spread out OR too large get re-clustered at tighter eps:

| Constant | Value | Role |
|----------|-------|------|
| `MAX_SINGLE_OBJECT_EXTENT` | 2.5 m | Trigger: max bbox dimension |
| `MAX_SINGLE_OBJECT_POINTS` | 15,000 | Trigger: point count |
| `REFINEMENT_EPS_FACTOR` | 0.7 | Refined eps = 70% of original |
| `REFINEMENT_MIN_POINTS` | 5 | DBSCAN core-point min (same as original) |
| `REFINEMENT_MIN_CLUSTER` | 200 | Min sub-cluster size |
| `MAX_SUB_CLUSTERS` | 30 | If splitting produces >30 fragments → keep original |

Two additional keep-as-is guards (not just the 30-fragment cap):
- If refinement yields **≤ 1 valid sub-cluster**, the original is kept (nothing to split)
- If refinement yields **> MAX_SUB_CLUSTERS**, the original is kept (over-fragmented)

### PCA-Based Cluster Classification

Each cluster is classified by `classify_cluster()` using PCA eigenvalues, bounding-box geometry, vertical position, and wall proximity. Rules are checked in order; the first match wins.

#### Rule 0 — Ceiling-attached → furniture
```
not near_floor AND not grounded
```
Catches chandeliers, light fixtures, HVAC, ceiling fans. Always removed.
- `near_floor = bottom ≤ HEIGHT_MIN + HEIGHT_RANGE * 0.25`
- `grounded = bottom ≤ HEIGHT_MIN + HEIGHT_RANGE * 0.15`

#### Rule 1 — Door / Wall Fragment → `door_or_wall` (merged back into walls)
Four sub-checks. Any one triggers:

1. **Strong door signal** — `is_planar AND is_tall AND is_thin_slab AND thin_axis_is_horizontal`
   - `is_planar = planarity > 0.35 OR thickness < 0.10 OR thickness_ratio < 0.08`
   - `is_tall = h_span > HEIGHT_RANGE * 0.40`
   - `is_thin_slab = thickness < 0.12`
   - `thin_axis_is_horizontal = |pca_thin_axis[vertical_axis]| < 0.40`

2. **Near known wall plane** — `is_tall AND near_wall_plane AND is_planar AND not is_partial_height`
   - `near_wall_plane` = centroid within 0.10 m of some wall plane AND PCA-thin-axis · wall_normal > 0.75
   - The `not is_partial_height` guard (Filter C) blocks counter-backs and uppers that happen to align with a known wall plane from being merged into walls. See **Filter C** below.

3. **Full-height structural** — `grounded AND reaches_ceiling AND h_span > HEIGHT_RANGE * 0.55`, then `(is_planar OR is_thin_slab) AND is_wall_thickness`
   - `reaches_ceiling = top ≥ HEIGHT_MIN + HEIGHT_RANGE * 0.80`
   - `is_wall_thickness = thickness ≤ 0.30 m` — Filter C addition; blocks deep full-height cabinets (>30 cm thick) from being reclassified as walls even if PCA reads as planar.

4. **Tall thin slab near wall** — `is_tall AND is_thin_slab AND close_to_wall_surface`
   - `close_to_wall_surface` = centroid within 0.30 m of any wall point (KDTree, k=1)

**Filter C — wall-attached furniture safeguards** (clustering.py 196–202): two predicates computed before the four sub-checks above and consumed by sub-checks #2 and #3:
- `is_partial_height = (not reaches_ceiling) AND (gap_to_ceiling > FURNITURE_MIN_CEILING_GAP)` — same predicate Filter A uses in Phase 0, applied here to block "partial-height + near-wall-plane" clusters from being merged back into walls.
- `is_wall_thickness = thickness ≤ 0.30 m` — typical interior walls are ≤ 0.30 m thick; deeper clusters are cabinets.
- Together they catch counter-backs, kitchen uppers, and cabinet runs that geometrically resemble walls.

**Note on commit history:** filters were experimented with as A/B/C/D/E. Filters B and E were reverted as over-aggressive (commit `fb5ab23`). Only **A** (Phase 0) and **C** (classify_cluster Rule 1) are live in current code.

#### Rule 2 — Noise → discarded
- **Floating small:** `not near_floor AND extent.max() < 0.40 AND n < 3000`
- **Person-shaped:** `0.4 < h_span < 2.0 AND footprint_area < 0.6 AND sphericity > 0.03 AND not is_planar AND n < 8000 AND not grounded`
  - Note: `sphericity > 0.03` is a very low floor — the real filter is essentially **`not is_planar`** (the sphericity gate rejects only degenerate line-like clusters). Don't read the rule as "looks like a sphere."
- **Tiny volume:** `volume < 0.01 m³ AND n < 500`
- **Thin floating sliver:** `not near_floor AND thickness < 0.03 AND n < 2000`

#### Rule 3 — Furniture → removed
- `grounded AND volume > 0.02 AND n > 200`
- `near_floor AND footprint_area > 0.15 AND n > 200`
- `not is_planar AND close_to_wall_surface AND volume > 0.03 AND n > 500`

#### Default → furniture (with reason `"unclassified"`)
If nothing above matched, the cluster is removed. REST is already leftover after RANSAC took the real structure, so "when in doubt, remove" is the right bias.

### PCA Shape Descriptors

```python
eigenvalues = np.sort(np.linalg.eigvalsh(cov))[::-1]  # l1 ≥ l2 ≥ l3
linearity       = (l1 - l2) / l1            # high for edges / wires
planarity       = (l2 - l3) / l1            # high for flat surfaces
sphericity      =  l3 / l1                  # high for volumetric objects
thickness_ratio = sqrt(l3) / sqrt(l1)       # low for thin slabs
```

The thinnest PCA axis (3rd eigenvector) is the cluster's "normal direction." For walls and doors this axis should be horizontal (perpendicular to the wall face).

### Wall Proximity Check — two distinct tests

Both checks are computed for every cluster and used by different rules:

| Check | Criterion | Thresholds |
|-------|-----------|------------|
| `is_near_any_wall_plane` (plane equation) | centroid within ε of a wall plane AND PCA-thin-axis aligned with wall normal | `plane_dist_thresh=0.10 m`, `normal_align_thresh=0.75` (overrides the function's own defaults of 0.08 m / 0.80) |
| `close_to_wall_surface` (point cloud) | centroid within 0.30 m of the nearest wall point (KDTree, k=1) | 0.30 m |

The plane-equation check uses `plane_models.npy['wall_planes']`; the point-cloud check builds a KDTree on `_walls.ply` at runtime.

## Phase 2: Gap Filling

After furniture removal, structural surfaces have furniture-shaped holes. Three gap-fill functions run per surface — they are complementary, not alternatives.

### `fill_plane_gaps(points, normal, grid_res, closing_iters=3, oversample=2, max_grid_cells=10_000_000)`
The generic morphological infill. Used on floor, ceiling, and each individual wall plane.

Steps:
1. Fit a local 2D basis on the plane (`get_plane_basis`)
2. Project points into that basis
3. Build a binary occupancy grid at `grid_res`
4. Morphological closing (8-connectivity, `closing_iters` iterations)
5. `binary_fill_holes` to close enclosed furniture-shaped holes
6. New fill cells = `filled AND NOT original`
7. Generate `oversample² = 4` sub-points per cell with random jitter
8. Project back to 3D on the fitted plane

Safety: aborts early (returns empty array) if `rows * cols > max_grid_cells` — prevents runaway memory on huge surfaces.

### `extend_floor_with_wall_boundary(floor_pts, wall_pts, ..., closing_iters=5)`
Fills areas bounded by walls but missing floor points (e.g. wall-corner shadows from the scanner).

- Uses only the **bottom 20%** of wall height as "base points" (`base_threshold = wall_h.min() + wall_h_range * 0.20`) — isolates the floor/wall join line
- Requires ≥ 50 base points, else aborts
- Projects `floor_pts + wall_base_pts` into the floor's plane basis
- Closes the combined mask with `closing_iters=5` (more aggressive than other strategies)
- Subtracts cells already covered by the floor's own closed mask (3 iters)

### `extend_floor_with_ceiling_mask(floor_pts, ceiling_pts, ..., ceiling_closing_iters=3)`
Uses the ceiling's footprint as a stencil for where floor "should" exist. Furniture occludes the floor from the scanner but almost never occludes the ceiling — any XY cell with ceiling but no floor is furniture-occlusion and gets synthesized via the floor plane equation.

- **Two separate closings** happen here (don't confuse them):
  - Ceiling mask: closed with `ceiling_closing_iters=3` (parameter)
  - Floor mask: closed with hard-coded **3 iterations**
- Extension mask = `ceil_mask AND NOT floor_mask`
- New points synthesized on the floor plane equation, not just at mean height

Floor gap-fill therefore produces up to three overlapping point sets: plane-infill + wall-boundary extension + ceiling-mask extension. All three are merged before density homogenization.

### Wall Gap Filling
Walls can't use `fill_plane_gaps` directly because `_walls.ply` contains many planes facing different directions. Instead:

- Iterative RANSAC plane extraction, up to 20 planes (`max_wall_planes = 20`)
- Per-iteration: `distance_threshold = RANSAC_THRESHOLD * 2`
- Each plane's inliers are re-clustered with `DBSCAN_EPS * 0.8` to keep only the largest contiguous component — prevents merging parallel walls that happen to share a plane equation
- Minimum points per plane: `max(200, 2% of wall_pts_all)`
- `fill_plane_gaps` runs with `closing_iters=2` (less aggressive for walls)

### Grid Resolution
```python
sample = random_choice(structural_points, 5000)
nn_dists = KDTree(sample).query(sample, k=2)
GRID_RES = median(nn_dists[:, 1])
```
Derived from local point spacing on a **5000-point random sample** — small run-to-run variation is normal.

### Density Homogenization
All fill points are concatenated with the colored structural cloud, then voxel-downsampled at `VOXEL_SIZE = GRID_RES * 0.9`. This makes fill regions indistinguishable from original-scan regions — uniform density everywhere. Output goes to `_structural_filled.ply`.

## Output Files

| File | Contents |
|------|----------|
| `_rest_clustered.ply` | REST with cluster colors (tab20 colormap, noise = black) |
| `_cluster_labels.npy` | Per-point cluster labels |
| `_classification.npy` | Dict: `cluster_id → (label, reason_string)` |
| `_walls_cleaned.ply` | Walls after reclamation (doors removed, furniture reclaimed, door/wall reclassifications merged in) |
| `_structural_clean.ply` | Floor + ceiling + cleaned walls (no fill points) |
| `_structural_filled.ply` | Structural + all gap fill, density-homogenized — **input for the next stage** |
| `_gap_fill_only.ply` | Fill points only, for visual inspection |
| `_furniture_removed.ply` | Furniture-only cloud |
| `_doors_removed.ply` | Removed door panels (written only if any found) |
| `_ceiling_infra_removed.ply` | Wired up to write when `n_ceiling_infra > 0`, but the predicate that increments it is structurally unreachable inside `if is_wall:` — see dead-code warning in Phase 0. In practice the file is never produced. |
| `_reclaimed_doors_walls.ply` | Clusters reclassified by Rule 1 (written only if any) |
| `_noise.ply` | DBSCAN noise + classification noise (black) |
| `_full_segmented.ply` | Complete scene with all categories |

## Troubleshooting

### Symptom — A door is being removed as furniture (ends up in `_furniture_removed.ply`)
**Cause:** The door cluster failed every Rule 1 sub-check. Usually because the door has real depth (handle hardware, decorative frame) which defeats the planarity / thickness tests.
**Solution:**
- Open `_classification.npy` and look up the cluster's reason string
- Check `planarity`, `thickness`, and whether `thin_axis_is_horizontal` was true
- If the door *is* near a known wall plane, the Rule 1 sub-check #2 should catch it — verify the centroid is within 0.10 m of a wall plane in `plane_models.npy['wall_planes']`
- Last resort: relax `is_planar` by raising the `thickness` bound (0.10 → 0.15) or the `planarity` bound (0.35 → 0.25), but this risks misclassifying more furniture

### Symptom — `_ceiling_infra_removed.ply` never appears (HVAC / ducts stay in walls)
**Cause:** The `is_ceiling_infra` branch is **dead code** — it's nested inside `if is_wall:` which already requires `reaches_floor=True`, making `ceiling_only` always False.
**Solution:** Restructure Phase 0 so the ceiling-infra check runs **outside** `if is_wall:` (alongside `reaches_floor`, not inside it). Alternatively, move the check into Rule 1 of `classify_cluster` using `is_ceiling_attached` logic.

### Symptom — Furniture is being kept as structural (ends up in `_structural_clean.ply`)
**Cause:** The cluster was classified as `door_or_wall` or `keep_structural` (empty default "else" branch). Typically tall thin bookshelves masquerading as wall panels.
**Solution:**
- Check `_classification.npy` for `"full_height"` or `"near_wall_plane"` reasons
- Tall cabinets tend to hit Rule 1 sub-check #3 when `is_thin_slab` fires from `thickness_ratio < 0.08` even though the actual depth is ~0.4 m
- Tighten Rule 1 sub-check #1 by raising the 40%-height requirement, or add a volume gate (`volume < 0.05`) to the `is_planar OR is_thin_slab` branch in sub-check #3

### Symptom — Real walls reclaimed as furniture in Phase 0
**Cause:** Wall cluster failed `is_wall = tall_enough AND reaches_floor`. Half-walls, walls above railings, or heavily occluded walls that don't touch the floor.
**Solution:**
- Lower `WALL_RECLAIM_HEIGHT_RATIO` (0.30 → 0.20) if walls are consistently shorter than 30% of room height
- Lower the `reaches_floor` threshold (0.20 → 0.30) if there's always a gap at the floor join (e.g. baseboards removed from `_walls.ply`)
- Check the safety fallback didn't trigger: if ALL walls fail, removals are reverted and you'll see no changes at all

### Symptom — Real narrow wall removed as "door"
**Cause:** A real wall with `h_span ≥ 55% height`, `max_span ≤ 1.5 m`, AND `footprint ≤ 0.50 m²` hits all three door gates.
**Solution:** Raise `DOOR_MAX_FOOTPRINT_M2` carefully (0.50 → 0.30 m²) — door leaves are typically 0.03–0.10 m²; going tighter rules out narrow walls while still catching doors.

### Symptom — Gap fill creates points in wrong locations
**Cause:** The locally-fitted RANSAC plane for that surface is wrong. `fill_plane_gaps` constrains fill to the *fitted* plane, not the original scan.
**Solution:**
- Open `_gap_fill_only.ply` to see exactly where fill was generated
- For floors/ceilings: the plane is fit from `_floor.ply` alone — if that cloud is tilted, fill is tilted too
- For walls: the iterative extraction can produce a bad plane if a single scan line is elected as inliers — check `DBSCAN_EPS * 0.8` refinement actually kept the largest component
- Grid too large → `max_grid_cells = 10_000_000` aborts the surface silently (look for "Grid too large" in stdout)

### Symptom — Clusters too coarse (separate objects merge)
**Cause:** `CLUSTERING_EPS = min(RANSAC_THRESHOLD * 5, 0.06)` hit the 0.06 m ceiling for dense scans, letting adjacent objects touch.
**Solution:** Lower `CLUSTERING_EPS_MAX` (0.06 → 0.04) in `clustering.py`. Oversized-cluster splitting is the built-in safety net for this case (`REFINEMENT_EPS_FACTOR = 0.7`) — check that it's triggering (look for "split into N sub-clusters" in stdout).

### Symptom — Clusters too fine (single object fragments into many)
**Cause:** `RANSAC_THRESHOLD` is unusually small (very dense cloud), making `CLUSTERING_EPS` smaller than the real point spacing between object sides.
**Solution:**
- Check `plane_data['threshold']` — if it's below 0.005 m, RANSAC was tuned for a very dense scan
- Raise `CLUSTERING_EPS_MULTIPLIER` (5 → 8) or `CLUSTERING_EPS_MAX` (0.06 → 0.10) to let DBSCAN merge at coarser scale

### Symptom — Person walks through scan, stays as furniture
**Cause:** The person-shape rule requires `not grounded`. A person standing on the floor will pass through (grounded=True), hit Rule 3, and be classified as furniture.
**Solution:** This is intentional (standing people are hard to distinguish from thin standing furniture). The person-shape rule only catches floating mid-scan bodies. If production scans frequently have walking people, add an explicit rule using the `sphericity` / `linearity` signature before Rule 3.

## Key Constants Reference

| Constant | Value | Location | Affects |
|----------|-------|----------|---------|
| `MIN_CLUSTER_POINTS` | 200 | clustering.py:36 | Phase 1 noise gate, oversized-split minimum |
| `CLUSTERING_EPS_MULTIPLIER` | 5 | clustering.py:38 | DBSCAN eps on REST |
| `CLUSTERING_EPS_MAX` | 0.06 | clustering.py:39 | Cap on DBSCAN eps |
| `CLUSTERING_MIN_POINTS` | 5 | clustering.py:40 | DBSCAN core-point min |
| `WALL_RECLAIM_HEIGHT_RATIO` | 0.30 | clustering.py:42 | Phase 0 wall height gate |
| `DOOR_MAX_HORIZ_SPAN_M` | 1.5 | clustering.py:45 | Phase 0 door detection |
| `DOOR_MAX_FOOTPRINT_M2` | 0.50 | clustering.py:46 | Phase 0 door detection |
| `DOOR_MIN_HEIGHT_RATIO` | 0.55 | clustering.py:47 | Phase 0 door detection |
| `CEILING_INFRA_MIN_BOTTOM_RATIO` | 0.40 | clustering.py:50 | Wired into `is_ceiling_infra` predicate but predicate is unreachable inside `if is_wall:` — see Phase 0 dead-code note |
| `FURNITURE_MIN_CEILING_GAP` | 0.40 m | clustering.py:57 | Filter A (Phase 0) and Filter C (Rule 1) — partial-height cabinet detection |
| `REFINEMENT_EPS_FACTOR` | 0.7 | clustering.py:60 | Oversized-cluster split |
| `REFINEMENT_MIN_POINTS` | 5 | clustering.py:61 | Oversized refinement DBSCAN core-point min |
| `REFINEMENT_MIN_CLUSTER` | 200 | clustering.py:62 | Oversized refinement min sub-cluster size |
| `MAX_SINGLE_OBJECT_EXTENT` | 2.5 m | clustering.py:63 | Oversized trigger |
| `MAX_SINGLE_OBJECT_POINTS` | 15,000 | clustering.py:64 | Oversized trigger |
| `MAX_SUB_CLUSTERS` | 30 | clustering.py:65 | Split fragment cap |

## Architecture Notes

### Inter-stage contract
`_plane_models.npy` is the only config surface between RANSAC and this stage. Keys consumed:
- `threshold` — drives `CLUSTERING_EPS`
- `dbscan_eps` — drives wall-reclamation eps (× 0.5) and wall-plane refinement eps (× 0.8)
- `height_range` — used for all "tall" / "grounded" / "reaches_ceiling" thresholds
- `wall_planes` — list of `(plane_eq, n_points)` tuples; only plane equations are used here

If you modify any of these keys in `ransac/pipeline.py`, verify this stage still loads them (see `ransac` skill).

### DBSCAN parameters are module-level constants, not a dataclass
Unlike the RANSAC stage, clustering does not have a `ClusteringConfig` — all tunables live as `CLUSTERING_*` / `WALL_RECLAIM_*` / etc. constants at the top of `clustering.py`. This makes quick edits easy but means there's no CLI override path. Note: `config.py` in the repo contains `SegmentationConfig`, which belongs to the **next** stage (region growing / area measurement), not this one.

### Known dead code
- **Ceiling-infrastructure removal** in Phase 0 (see warning above). The `_ceiling_infra_removed.ply` file is never produced.

### Standalone invocation
The `if __name__ == "__main__":` block uses a hardcoded Windows run-folder path (line 1343). It's for developer debugging only — production runs always come through `run_pipeline.py`, which passes the correct paths and `visualize=False`.

### Cross-references
- RANSAC inputs & the `plane_models.npy` contract: see `ransac` skill
- Wall geometry heuristics & furniture filters that run *before* this stage: see `wall-detection` skill
- What consumes `_structural_filled.ply` (region growing, room segmentation, area computation): see `area-measurement` skill
- Initial cloud preparation & coordinate conventions: see `preprocessing` skill
