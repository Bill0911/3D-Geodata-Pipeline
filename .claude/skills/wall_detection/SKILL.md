---
name: wall-detection
description: Wall detection subsystem inside the RANSAC pipeline — multi-pass strategy (strict/medium/relaxed), recovery mechanisms (iterative, L-wall, small wall, spatial cluster, REST cluster), 5 furniture filters, and the local-ceiling reference system for sub-room walls. Load when debugging wall capture rate, tuning wall-specific parameters, investigating why a real wall is being removed, why furniture is classified as a wall, adding a new recovery or filter step, or working inside `ransac/pipeline.py` wall functions (`detect_walls_*`, `recover_wall_*`, `filter_*`, `find_local_ceiling`, `split_thick_walls`).
---

# Wall Detection

## Load this skill when

- A wall is being missed, split, merged with furniture, or removed by a filter
- Tuning `PipelineConfig` wall parameters (`wall_height_span_ratio_*`, `small_wall_*`, `spatial_cluster_*`, `local_ceiling_*`, `roughness_*`)
- Adding a new detection pass, recovery step, or furniture filter
- Reading wall detection console output and mapping it to source functions
- Working on sub-room walls in buildings with high main ceilings (factories, lofts)

Parent skill: `ransac` (the orchestrator).

## Overview

Wall detection is the most complex subsystem in the RANSAC pipeline. It uses a multi-pass strategy with progressively relaxed thresholds, multiple recovery mechanisms to catch walls that RANSAC misses, and a chain of furniture filters to remove false positives.

All wall detection functions live in `ransac/pipeline.py`. The orchestrator is `extract_walls()`; post-pipeline filters run in `process_single_storey()` *after* `extract_walls` returns.

## Wall Geometry Criteria

A DBSCAN cluster is classified as a wall if ALL of these pass:

| Criterion | Requirement | Why |
|-----------|-------------|-----|
| **Height span** | ≥ X% of room height (varies by pass) | Walls are tall |
| **Floor / ceiling reach** | bottom ≤ floor + 15% OR top ≥ ceiling − 15% | Walls are anchored |
| **Horizontal width** | ≥ `min_wall_width` (0.3 m) | Rejects pipes / columns |
| **Planarity** | implicit (RANSAC inliers) | Must lie on a plane |

Height span ratio varies by pass:

- **Strict (60%)** — obvious walls first
- **Medium (45%)** — walls with scanning gaps
- **Relaxed (35%)** — walls partially occluded by furniture

Anchor zones: `reaches_floor = ch_min <= height_min + height_range * 0.15` and `reaches_ceiling = ch_max >= height_min + height_range * 0.85`. The 15% margin accounts for scanning shadows near floor/ceiling junctions.

## Detection Passes

### Pass 1 — Standard RANSAC (strict)
`detect_walls_single_pass()` — classic RANSAC on all wall candidates.

- Fits planes iteratively; DBSCAN clusters each plane's inliers
- Normal-consistency filter rejects inliers whose normals disagree with the fitted plane. Effective threshold is `max(INLIER_NORMAL_ALIGNMENT, 0.1)` — there's a floor of 0.1 to prevent fully disabling the filter on bad data
- **Quarantine mechanism:** after 5 consecutive full rejections, quarantined points are returned to `remaining` (breaks deadlocks where RANSAC keeps fitting the same bad surface)
- Non-wall clusters (short, floating, or narrow) are tracked as "pending furniture" and logged with the exact reject reason

### Pass 2 & 3 — Normal-Clustered Detection
`detect_walls_normal_clustered()` — pre-separates points by azimuth angle, then runs RANSAC within each bin.

**Why this exists:** Standard RANSAC is a dominant-plane finder. In a room with one large wall and one small perpendicular wall, RANSAC always finds the large wall first. The small wall's points are scattered among the large wall's inliers as noise. By binning points by their normal's horizontal direction (azimuth), perpendicular walls end up in different bins and can be found independently.

- Azimuth binning: 15° bins; opposing normals mapped to the same bin via `az % pi`
- Pass 2: `max_planes_per_bin = 5`. Pass 3: `max_planes_per_bin = 3`
- `merge_coplanar_clusters()` runs after DBSCAN to reunite fragments on the same plane (Union-Find, 2 m centroid distance threshold)
- Consumed points tracked via coordinate-set matching (`np.round(pts, 6)`)

### Between Passes — Recovery + L-Wall Sweep

**`recover_wall_points_iterative()`** — reclaims remaining points near detected walls:

- Point-to-plane distance < `threshold * 2`
- Normal alignment check
- Spatial proximity to existing wall points (KDTree query, radius = `spatial_proximity_radius = 0.18`)
- Runs up to 5 iterations (converges when no more points are recovered)

**`detect_adjacent_walls()`** — L-wall adjacency sweep:

- For each detected wall, searches nearby remaining points (within `edge_search_radius`) with perpendicular normals
- `edge_search_radius = 0.40` post-pass-1 (uses `height_span_medium = 0.45`)
- `edge_search_radius = 0.50` post-pass-3 (uses `height_span_relaxed = 0.35`)
- Runs RANSAC locally on candidates
- Verifies perpendicularity: `|cos(angle)| < 0.50` (i.e., angle > 60°)
- **Relaxed width:** `MIN_WALL_WIDTH * 0.5` for L-wall faces (catches the short edge of an L)

## Recovery Mechanisms (Post-Pass)

### Small Wall Recovery
`detect_small_walls()` — catches narrow partition walls (sliding doors, room dividers) that main passes miss because their DBSCAN clusters are too small (< `min_wall_points = 450`).

Uses a lower point threshold (`small_wall_min_points = 50`) but STRICTER geometry (relative to pass 3):

- Height span ≥ `small_wall_height_span_ratio` (default **0.45**, i.e. 45% — *not* 60% as the function's own Python docstring claims; the real behavior tracks the config)
- Reaches floor OR ceiling (same as main passes)
- Thickness ≤ `small_wall_max_thickness` (0.15 m — walls are thin; furniture is bulky)
- Width ≥ `MIN_WALL_WIDTH` (0.3 m)
- Uses the azimuth-binned approach (same as passes 2 / 3)
- Alignment threshold: `max(INLIER_NORMAL_ALIGNMENT * 0.85, 0.1)` — slightly more permissive than main passes

### Spatial Cluster Recovery
`recover_wall_clusters()` — bypasses RANSAC entirely. In azimuth bins with 15–22k points, minority wall surfaces (200–500 pts) are never selected by RANSAC.

Strategy:

1. DBSCAN on remaining points with `eps = ransac_threshold × spatial_cluster_eps_multiplier (=5.0)` → spatially coherent clusters
2. Fit a plane to each cluster → planarity check with an **adaptive threshold**:

   ```python
   noisy_t = min(1.0, max(0.0, INLIER_NORMAL_ALIGNMENT / 0.35))
   min_planarity = spatial_cluster_min_planarity_noisy * (1 - noisy_t)
                 + spatial_cluster_min_planarity       * noisy_t
   max_thickness = spatial_cluster_max_thickness      * (1 - noisy_t)
                 + small_wall_max_thickness            * noisy_t
   ```

   i.e. interpolates between 0.50 (noisy) ↔ 0.70 (clean) planarity, and 0.20 ↔ 0.15 m thickness. When normals are noisy, planarity AND thickness are relaxed together.

3. Verify wall criteria: height span, floor / ceiling reach, verticality (`|normal_v| < 0.5`), width, thickness
4. **Local ceiling fallback:** if a wall reaches the floor but fails the global height span check and `local_ceiling_enabled = True`, calls `find_local_ceiling()` to detect a dropped / sub-room ceiling near the wall's top. If found, revalidates height span against the **local** height range.

### Local Ceiling Reference System
`find_local_ceiling()` — probes for dropped / sub-room ceilings near the top of a wall cluster.

**Problem:** In buildings with high main ceilings (factories, farmhouses, lofts), sub-room walls only reach a dropped local ceiling. These walls fail global height span checks (e.g., a 2.5 m wall in a 5 m-tall space = 50% span).

**Algorithm:**

1. Find non-cluster points within the wall's XY footprint + `local_ceiling_xy_pad` (1.0 m)
2. Search near the wall's top edge ± `local_ceiling_height_tol` (0.5 m)
3. Require `local_ceiling_min_points` (30) horizontal points with `local_ceiling_min_h_spread` (0.5 m) horizontal extent
4. Return the local ceiling height if found, `None` otherwise

**Effect:** Wall height span is revalidated against floor-to-local-ceiling range using `local_ceiling_span_ratio = 0.60`. A 2.5 m wall under a 2.8 m dropped ceiling passes at ~89% span.

This runs **twice:** once inside `extract_walls()` (during spatial cluster recovery) and again in the post-pipeline spatial cluster recovery in `process_single_storey()`.

### REST Cluster Wall Extraction
`extract_walls_from_rest_clusters()` — handles large composite clusters (wall + nearby furniture mixed) that fail spatial cluster recovery because overall planarity is too low.

Runs RANSAC **within** each large cluster to peel off planar wall layers, leaving non-planar remainder as furniture.

Hardcoded function defaults (not in `PipelineConfig`):

- `min_cluster_points = 1000` — only considers "large" clusters
- `height_span_ratio = 0.45` — full-height requirement
- `max_thickness = 0.20` — must be thin
- `min_plane_inliers = 200` — each extracted plane
- **Up to 3 planes per cluster**
- Plane verticality check: `|normal_v| ≤ 0.5` required
- DBSCAN eps = `ransac_threshold * 8.0` (separate from main DBSCAN_EPS)

## Furniture Filters

Filters run in sequence. Order matters — earlier filters remove obvious cases so later filters have fewer false matches.

### 1. Thickness Filter — `split_thick_walls()`
Real walls are < 0.25 m thick in a point cloud. Thicker "walls" are wall+cabinet composites.

- Computes signed point-to-plane distances, then finds the largest gap
- Gap search is limited to the 10%–90% percentile range to avoid splitting on tail outliers
- `min_gap = (thickness - max_wall_thickness) * 0.3` — gap must be substantial
- Splits into two layers; validates each independently (thickness, height span, reach, width)
- Kept layers are re-fitted with RANSAC to get a fresh plane equation
- Rejected layers go back to `remaining`

### 2. Wall-Attached Furniture Extraction — `furniture_extraction()`
DBSCAN within each wall to find disconnected furniture pieces.

- `dbscan_eps = DBSCAN_EPS * 0.7` (tighter than detection)
- "Definitely wall" clusters: reach floor/ceiling (using 20% margin here — *not* 15%) AND tall (≥ 50% height_range)
- Remaining clusters: if connected to wall (< `connectivity_radius = 0.25 m`) AND small (< `min_furniture_size = 800` pts) → kept as wall fragment; otherwise → extracted as furniture

### 3. Parallel Furniture Filter — `filter_parallel_furniture()`
Removes surfaces parallel to (|cos angle| > 0.85) and close (0.10–1.0 m) to a taller/wider wall. Kitchen counters, cabinets, shelves sit 0.3–0.8 m in front of the wall behind them. Real parallel walls are separated by room width (> 2 m).

Two detection modes:

- **Height-based:** wall i is shorter than wall j (`span_ratio < 0.70`)
- **Width-based:** wall i is narrower than wall j (`width_ratio < 0.50`, width < 1.5 m, distance ≥ 0.30 m). Catches floor-to-ceiling wardrobes that match wall height.

**Sub-room wall escape clause (height mode only):** if the shorter wall i has `span ≥ min_storey_height (1.8 m)` AND reaches the floor, it's treated as a sub-room wall, not furniture. Without this, legitimate room dividers shorter than the main walls would be removed.

### 4. Horizontal Cap Filter — `filter_furniture_by_horizontal_cap()`
Furniture has a horizontal top surface; real walls connect to the ceiling.

- Only considers walls that DON'T reach the ceiling (ceiling_level = height_min + 0.85 × height_range)
- Pre-filters REST to horizontal surfaces (`|n_v| > 0.6`)
- If ≥ `min_cap_points = 15` horizontal points are found within `cap_search_radius = 0.30 m` of the wall's top edge (top = 97th percentile of heights) → furniture

Runs only in the post-pipeline section of `process_single_storey`, not inside `extract_walls`.

### 4b. Layer-Stacking Filter — `filter_furniture_by_layer_stacking()`
Column-completeness test based on Fotsing 2024 (BTU Cottbus PhD, ch. 3.2). Complements the cap filter: where the cap filter requires positive horizontal-cap points in REST, this filter requires only the cluster's own vertical-layer pattern, so it survives REST being drained.

The dataclass default is `layer_stacking_enabled: bool = False`, but the **module-level `CONFIG = PipelineConfig(layer_stacking_enabled=True, …)` flips it on by default for `process_single_storey`**. Standalone callers constructing their own `PipelineConfig` must opt in explicitly.

- Slices the storey range `[height_min, height_min + height_range]` into `layer_stacking_n_layers = 10` horizontal layers (top edge inclusive — points exactly at ceiling go in the last layer).
- **Density-aware per-layer threshold** (`layer_stacking_density_aware = True`): a layer counts as occupied only when it holds at least `max(layer_stacking_min_layer_points = 3, layer_stacking_density_ratio × cluster_size)` points. Default ratio = `0.04` → a 700-pt cluster needs 28 pts/layer, not 3. Without this, a handful of clustering-noise stragglers pulled into the wall *above* a counter falsely "fill" the gap layers and the cluster scores 10/10 binary presence even though 95% of its mass sits at counter height. Set `layer_stacking_density_aware = False` to revert to the absolute floor.
- Cluster passes if `layer-presence ratio ≥ layer_stacking_min_presence = 0.75` (≥ 8/10 layers occupied).
- Failing clusters branch on the present-layer pattern:
  - **Contiguous block, missing at TOP** (`first_present == 0`, `last_present < n_layers - 1`) → cabinet pattern, runs the sub-room safety stages below.
  - **Contiguous block, missing at BOTTOM** (cluster floats high) → kept; left to `filter_ceiling_fixtures` to avoid double-flagging.
  - **Non-contiguous (`layer_stacking_split_hollow = True`, default ON)** → inspects the contiguous floor-anchored bottom block. If it is at least `layer_stacking_hollow_min_block_layers = 2` thick **and** its top edge sits below `height_min + min_storey_height` (1.8 m above floor), the cluster is flagged as furniture (counter / cabinet w/ noise / counter+wall composite). Otherwise kept as uncertain. Without this branch, kitchen islands fused with the co-planar wall behind them produce non-contiguous patterns (e.g. `####.#.####`) and silently survive as walls.
- **Sub-room wall safety, three stages** (apply to the contiguous-bottom-anchored cabinet path; the non-contiguous hollow-split branch goes straight to flag/keep without probing):
  - *Short-circuit:* if `cluster_top < height_min + min_storey_height` (1.8 m above floor by default), the cluster cannot be a sub-room wall → flag immediately, no probe. Catches counters, base cabinets, kneewalls.
  - *Ceiling-exclusion clamp:* the probe's upper search bound is `min(cluster_top + local_ceiling_height_tol, height_min + height_range - 0.20)`. Without this clamp, a cluster whose top is within ~0.5 m of the actual ceiling would have its probe band reach the ceiling itself and pick up the ceiling's horizontal-normal points, falsely exempting the cluster. If clamping leaves no headroom (cluster top within 0.20 m of ceiling), the probe is skipped — at that point the cluster effectively reaches the ceiling and would already have passed `min_presence`.
  - *Above the threshold and below the clamp:* probe for a HORIZONTAL-normal local ceiling. Inlined (not `find_local_ceiling()`); requires `|n_v| > 0.6` on candidate points — without this, the wall continuing UP behind a tall cabinet masquerades as a local ceiling and the cabinet escapes.
  - Reuses `local_ceiling_*` config (xy_pad, height_tol, min_points, min_h_spread).
- Skips clusters with fewer than `layer_stacking_min_cluster_points = 100` points.

Every per-cluster decision logs the actual layer pattern as `pat=##.##.####` so the post-run `ransac.log` shows what fired without needing a separate diagnostic script. The header line at filter start prints the effective threshold formula when density-aware is on.

Runs only in the post-pipeline section, between the cap filter (B) and the ceiling-fixture filter (C). Order rationale: cap filter catches cabinets that left cap-points in REST; layer-stacking catches the residual where REST was drained. Ceiling-fixture filter still owns the bottom-missing case.

**Known limitations:**
- *Wall with a low/mid-height window* (sill < 1.8 m, lintel > 1.8 m) has the same `####.....##` signature as the counter+wall composite — the hollow-split branch will flag it. Set `layer_stacking_split_hollow = False` per-scan if this case appears in your data.
- *Floor-to-ceiling cabinetry* (built-in pantries that genuinely reach the ceiling with dense points throughout — Fotsing p.52) still defeats the filter even with density-awareness, because every layer legitimately contains > 4 % of cluster points. The parallel-furniture filter handles these, but only fires when the wall *behind* the cabinet has been independently detected.

### 5. Ceiling Fixture Filter — `filter_ceiling_fixtures()`
Removes chandeliers, light rails, ducts, and floating objects.

- **Ceiling fixture:** reaches ceiling but NOT floor, span < 80% height_range
- **Floating object:** reaches NEITHER floor nor ceiling (people, hanging decorations)

Runs only in the post-pipeline section.

### 6. Surface Roughness Filter — `filter_non_planar_surfaces()`
The most fundamental discriminator.

- Real walls have roughness ~ 0.01–0.02 m (scanner noise only)
- Non-planar objects (people, chandeliers, curved furniture) have roughness ~ 0.05–0.15 m
- Threshold: `config.roughness_max = 0.045` (mean absolute point-to-plane distance), *auto-scaled up* when normals are noisy (see `ransac` skill)
- Skipped if wall has fewer than `roughness_min_points = 50`
- Doesn't rely on height, position, or neighborhood — just whether the surface *is* a plane

Runs **twice:** once pre-final-recovery inside `extract_walls`, once in the post-pipeline section on all walls (including post-recovered).

## Troubleshooting

### Symptom: A cabinet / shelf is classified as a wall
- **Cause:** Parallel furniture filter didn't fire. *Solution:* Check if there's a larger wall behind it (distance 0.3–0.8 m). The filter requires a taller or wider parallel wall within 1 m. If no such neighbor exists, the filter can't fire.
- **Cause:** Horizontal cap filter didn't fire. *Solution:* Verify the furniture has horizontal top-surface points in REST (≥ 15 within 0.30 m of top). If REST was aggressively drained, cap detection fails. The layer-stacking filter is the next safety net (default ON in the module-level `CONFIG`) — it doesn't need REST cap points, only the cluster's own vertical-layer pattern. Open `ransac.log` and read the `LAYER-STACKING FURNITURE FILTER...` block: every cluster prints `pat=##.##.####` so you can see exactly which pattern fired.
- **Cause:** Layer-stacking filter saw the cluster as 10/10 binary presence (clustering noise stragglers filling every layer). *Solution:* Confirm `layer_stacking_density_aware = True` (default). Read the filter's header line in `ransac.log` — it should say `density-aware: ON (threshold = max(3, 4% × cluster size))`. If still 10/10 with density-aware on, the cluster is genuinely floor-to-ceiling (built-in pantry case Fotsing acknowledged as unsolved); only the parallel-furniture filter can catch it, and only when the wall *behind* the cabinet has been independently detected.
- **Cause:** Counter+wall composite produced a non-contiguous pattern that the legacy "scattered missing → kept (uncertain)" branch let through. *Solution:* Verify `layer_stacking_split_hollow = True` (default). The hollow-split branch flags non-contiguous clusters whose contiguous floor-anchored bottom block tops out below 1.8 m above floor. Look for `→ furniture (counter / cabinet w/ noise or composite)` lines in `ransac.log`.
- **Cause:** Cap filter exempted the counter as a "local ceiling". *Solution:* Look for `cap is a local ceiling` lines in the cap-filter block. The cap exemption fires when a wide horizontal surface sits above the cluster top — and a kitchen countertop fits that description. The layer-stacking filter is the second-line defense for this case; it runs after the cap filter and ignores the local-ceiling exemption.
- **Cause:** Thickness filter didn't split. *Solution:* Composite must be > 0.25 m thick AND have a clear gap in signed distances. A tightly-packed cabinet+wall may not have a gap.
- **Cause:** Roughness filter too permissive. *Solution:* Check if `roughness_max` was auto-scaled up (logged in console as "ROUGHNESS_MAX scaled …"). For clean LiDAR data you can override `roughness_max` lower.

### Symptom: A real wall is being removed by a furniture filter
- **Cause:** Parallel filter fired on an adjacent-room wall that looks like a parallel surface. *Solution:* Check `max_distance = 1.0` and `min_distance = 0.10`. Adjacent room walls are usually >2 m apart so shouldn't trigger; but narrow corridors can be borderline.
- **Cause:** Sub-room wall below escape-clause threshold. *Solution:* The escape clause only kicks in when height mode triggers AND `spans[i] ≥ min_storey_height (1.8 m)` AND wall reaches floor. A 1.6 m partition wall won't get the escape.
- **Cause:** Cap filter fired because wall doesn't reach ceiling. *Solution:* The filter only considers walls that don't reach the ceiling. If a wall should reach the ceiling but doesn't, the issue is upstream (preprocessing or RANSAC thresholds).
- **Cause:** Layer-stacking filter ate a sub-room wall whose dropped-ceiling probe failed. *Solution:* The filter's probe requires (a) cluster_top ≥ `height_min + min_storey_height` (1.8 m), and (b) ≥ `local_ceiling_min_points = 30` candidate points with VERTICAL normals (|n_v| > 0.6) within `local_ceiling_height_tol = 0.5 m` of cluster top, with horizontal spread ≥ `local_ceiling_min_h_spread = 0.5 m`. If the dropped ceiling has too few points, or its normals are too noisy to read as horizontal, the probe returns None. Either disable `layer_stacking_enabled`, increase `local_ceiling_height_tol`, or lower `local_ceiling_min_points`.
- **Cause:** Layer-stacking hollow-split flagged a wall with a low/mid window (sill < 1.8 m, lintel > 1.8 m). The `####.....##` pattern from a window is indistinguishable from a counter+wall composite by layer pattern alone. *Solution:* Set `layer_stacking_split_hollow = False` per scan, or bump `layer_stacking_hollow_min_block_layers` to 3 so a thin 2-layer counter pattern doesn't match. The non-split fallback reverts to the legacy "kept (uncertain)" behavior for non-contiguous clusters.
- **Cause:** Density-aware threshold demoted a thin but legitimate wall layer to "missing". A wall with sparse scanning in a couple of layers can drop below `4% × cluster_size` per layer. *Solution:* Lower `layer_stacking_density_ratio` to `0.02` (2 % of cluster size) or set `layer_stacking_density_aware = False` to revert to the absolute-3 floor.
- **Cause:** Roughness filter borderline case. *Solution:* If a real wall has roughness > 0.045, check preprocessing `consistency_threshold` — noisy normals produce noisy inliers.

### Symptom: Small partition wall not detected
- **Cause:** `small_wall_recovery_enabled = False`. *Solution:* Ensure it's enabled.
- **Cause:** Cluster below `small_wall_min_points = 50`. *Solution:* Verify post-preprocessing point count.
- **Cause:** Thickness > `small_wall_max_thickness = 0.15 m`. *Solution:* If the wall surface is "thicker" due to both surfaces of a thin wall being captured, it may exceed this. Try increasing to 0.20.
- **Cause:** Below the 45% height span requirement. *Solution:* A doorframe-height partition (2.1 m) in a 5 m room is only 42% — fails. `spatial_cluster_recovery` provides a second chance via DBSCAN-only + local-ceiling fallback.
- **Note:** The Python docstring on `detect_small_walls` currently claims "≥ 60%" — that's stale. Real behavior uses `config.small_wall_height_span_ratio` which defaults to 0.45.

### Symptom: Sub-room wall under dropped ceiling not detected
- **Cause:** `local_ceiling_enabled = False` (default True).
- **Cause:** Wall doesn't reach the floor. `find_local_ceiling()` only fires for floor-grounded walls that fail global height span. *Solution:* Increase `local_ceiling_height_tol` if the dropped ceiling is far above wall top (> 0.5 m gap).
- **Cause:** Dropped ceiling doesn't have enough points. *Solution:* Requires ≥ 30 horizontal points with ≥ 0.5 m horizontal spread near wall top. Increase `local_ceiling_xy_pad` if the search is missing nearby ceiling points.

### Symptom: Recovery is pulling furniture points onto walls
- **Cause:** `spatial_proximity_radius = 0.18 m` absorbs furniture within 18 cm of a wall. *Solution:* The final recovery uses `0.18 * 0.7 = 0.126 m` (tighter). Post-recovery furniture filters (parallel, cap, ceiling fixture, roughness) are designed to clean this up.

### Symptom: Too many L-walls detected (false positives near cabinet edges)
- **Cause:** L-wall filter uses `MIN_WALL_WIDTH * 0.5 = 0.15 m` relaxed width — catches short edges but also catches cabinet-adjacent strips. *Solution:* Rely on post-recovery filters (roughness, parallel) to clean up.

## Architecture Notes

- The pass 1/2/3 sequence is NOT exposed as enum or configurable steps — it's hardcoded in `extract_walls()`. To add a new pass, edit that function directly.
- All wall functions read module-level globals (`INLIER_NORMAL_ALIGNMENT`, `MIN_WALL_WIDTH`, `RANDOM_SEED`). In parallel mode each worker process has its own copy.
- Consumed-point tracking via `set(map(tuple, np.round(pts, 6)))` relies on FP rounding at 6 decimals for identity matching — this is stable for normal-scale scene coordinates but could false-match if coordinates have > 10 km magnitudes.
- `split_thick_walls` re-fits RANSAC on each kept layer to produce a fresh plane equation, so downstream the plane model corresponds to the split wall, not the composite.
