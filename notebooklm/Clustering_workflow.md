# DBSCAN Clustering Stage — Detailed Workflow

> **Purpose of this document:** A study companion for the *Clustering* stage of the 3D Geodata Pipeline. It walks through every sub-step that runs between *"a labelled floor / ceiling / walls / rest cloud comes out of RANSAC"* and *"a clean structural cloud with filled gaps goes out to room segmentation"*. It is written to be ingested by NotebookLM, so each section is self-contained and uses descriptive headings.

---

## 1. Where Clustering Sits in the Pipeline

The full pipeline is a sequence of four stages:

1. **Preprocessing** — denoise, downsample, estimate normals, optionally split storeys.
2. **RANSAC** — segment the cloud into *floor*, *ceiling*, *walls*, and *rest* using multi-plane RANSAC.
3. **DBSCAN clustering (this document)** — refine the *rest* into furniture / doors / noise, reclaim missed wall fragments, and fill furniture-shaped holes left in the structural surfaces.
4. **Area measurement** — convert the segmented cloud into floor-plan rooms and surface-area numbers.

Clustering is the **clean-up** stage. RANSAC is conservative — it labels points as walls only when they fit a strong plane hypothesis, and it puts everything ambiguous into REST. Clustering re-examines REST, decides which clusters are furniture (remove), which are misclassified walls or doors (merge back), and which are pure noise (discard). It also re-examines the wall cloud itself, because RANSAC's plane fits sometimes pull doors and HVAC ducts in alongside genuine walls.

**Inputs (from RANSAC's run folder)**

- `{base}_floor.ply` — floor points
- `{base}_ceiling.ply` — ceiling points
- `{base}_walls.ply` — wall points (may include door panels or duct slabs)
- `{base}_rest.ply` — everything that didn't fit a wall/floor/ceiling plane
- `{base}_plane_models.npy` — the inter-stage contract: RANSAC threshold, DBSCAN epsilon, height range, and per-wall plane equations

**Outputs**

- `{base}_structural_clean.ply` — floor + ceiling + cleaned walls (no fill)
- `{base}_structural_filled.ply` — structural cloud with morphological gap fill (this is the input to Stage 4)
- `{base}_walls_cleaned.ply` — walls after door / duct removal and after door/wall reclamation merges
- `{base}_furniture_removed.ply` — only the points classified as furniture (for inspection)
- `{base}_rest_clustered.ply` — REST coloured by cluster id (for inspection)
- `{base}_classification.npy` — per-cluster `(label, reason)` dictionary
- `{base}_cluster_labels.npy` — per-point cluster id array
- Optional inspection files: `_doors_removed.ply`, `_ceiling_infra_removed.ply`, `_reclaimed_doors_walls.ply`, `_gap_fill_only.ply`, `_noise.ply`, `_full_segmented.ply`

**Entry point:** `run_clustering(run_folder, base_name, visualize=False)` in `segmentation/clustering.py`.

---

## 2. Reading the RANSAC Contract

The very first thing the stage does is load `{base}_plane_models.npy` and unpack four values:

| Field | Used for |
|-------|----------|
| `threshold` | Adaptive distance tolerance — re-used for plane fitting in gap fill |
| `dbscan_eps` | Tighter eps for re-clustering walls and individual wall planes |
| `height_range` | Defines what "tall", "near floor", "reaches ceiling" mean for this storey |
| `wall_planes` | List of `(plane_eq, n_points)` pairs — the wall plane equations RANSAC accepted |

These four numbers parameterise every subsequent decision. Because the RANSAC threshold itself is derived from local point spacing, every later threshold in this stage scales correctly with cloud density automatically.

The clustering stage also computes one of its own derived constants right away:

```
CLUSTERING_EPS = min(RANSAC_THRESHOLD * 5, 0.06)  # capped at 6 cm
```

A multiplier of 5 lets DBSCAN tolerate the gaps inside furniture (chair legs, slats, etc.) without merging across rooms. The 6 cm cap prevents the multiplier from over-merging on very dense scans where the RANSAC threshold is already small.

The vertical axis is **detected from the data**, not assumed. The stage gathers all points (floor + ceiling + walls + rest), measures the X / Y / Z extents, and picks the axis with the smallest extent as vertical. Building height is much smaller than building footprint, so this heuristic is reliable. `HEIGHT_MIN` and `HEIGHT_MAX` are the 2nd and 98th percentiles of the vertical coordinate (robust to outliers).

---

## 3. Phase 0 — Wall Reclamation

Before touching REST, the stage re-examines the wall cloud itself. RANSAC's furniture filters during wall detection are aggressive but not perfect — door panels and HVAC ducts sometimes still slip through.

### 3.1 Re-cluster Walls With Tighter Eps

Walls are re-clustered with DBSCAN at `eps = DBSCAN_EPS * 0.5` and `min_points = 10`. The eps is half the value RANSAC used, so each *cluster* corresponds to a contiguous chunk of a single wall (or a door, or a duct), not an entire wall network.

For each wall cluster, three height-based facts are computed:

- `cluster_h_span` — vertical extent of the cluster
- `reaches_floor` — bottom is within 20 % of `HEIGHT_RANGE` of `HEIGHT_MIN`
- `reaches_ceiling` — top is within the top 20 % of `HEIGHT_RANGE`

A cluster is provisionally accepted as a wall if it is **tall enough** (`h_span ≥ 30 % of HEIGHT_RANGE`, controlled by `WALL_RECLAIM_HEIGHT_RATIO`) **and reaches the floor**. Anything else is sent back to REST as suspected furniture (typically half-walls, balustrades, planters, partial slabs).

### 3.2 Three Rejection Filters Inside the "Wall" Group

Even clusters that pass the height-and-floor test must clear three additional filters before being kept as walls:

**Filter 1 — Door panel detection.** A door leaf is a tall, very thin, narrow object. The filter triggers if all three hold:

- `cluster_h_span ≥ HEIGHT_RANGE * DOOR_MIN_HEIGHT_RATIO` (default 55 %)
- `max(horiz_span_0, horiz_span_1) ≤ DOOR_MAX_HORIZ_SPAN_M` (default 1.5 m)
- `footprint ≤ DOOR_MAX_FOOTPRINT_M2` (default 0.50 m²)

A typical door leaf is 0.6–1.0 m wide × 0.03–0.10 m deep, which lands well below the 0.50 m² footprint cap. The matched cluster is written to `{base}_doors_removed.ply` and excluded from the cleaned wall cloud.

**Filter 2 — Ceiling infrastructure.** HVAC ducts, beams, and ventilation units hang from the ceiling and never touch the floor, but RANSAC's plane fitter happily accepts the flat sides of a duct as a wall. The filter triggers if:

- `reaches_ceiling and not reaches_floor`
- `cluster_h_min > HEIGHT_MIN + HEIGHT_RANGE * CEILING_INFRA_MIN_BOTTOM_RATIO` (default 40 % up the room)

The matched cluster is written to `{base}_ceiling_infra_removed.ply`.

**Filter 3 — Partial-height furniture (Filter A).** A counter-back, base cabinet, or low partition reaches the floor and may even satisfy the 30 % height ratio, but its top sits well below the ceiling. The filter triggers if:

- `not reaches_ceiling`
- `gap_to_ceiling > FURNITURE_MIN_CEILING_GAP` (default 0.40 m)

These clusters are reclaimed back to REST so the classifier can decide their fate later. This is the filter that catches kitchen islands, reception counters, and benches that RANSAC missed.

### 3.3 Safety Guard — Don't Strip All Walls

If after applying these filters there are **no wall clusters left to keep**, the stage refuses to commit any of the removals. This protects against a pathological scan (e.g. a tiny test cloud) where every detected wall would be reclassified as furniture. Without the guard, the downstream room-segmentation stage would have nothing to segment against.

---

## 4. Phase 1 — DBSCAN Clustering on REST

After wall reclamation, REST has been *augmented* with everything the wall reclaimer rejected. Now DBSCAN runs on this enlarged cloud.

### 4.1 Initial Pass

```
labels = rest.cluster_dbscan(eps=CLUSTERING_EPS, min_points=CLUSTERING_MIN_POINTS)
```

with `CLUSTERING_MIN_POINTS = 5`. Any cluster with fewer than `MIN_CLUSTER_POINTS = 200` points is downgraded to noise. Labels are then renumbered to be contiguous starting at 0.

### 4.2 Oversized Cluster Splitting

DBSCAN's main failure mode is **chaining**: two distinct objects connected by a thin bridge of points get fused into one giant cluster. The splitter detects this and re-clusters with a tighter eps.

A cluster is sent to the splitter if either:

- Its bounding-box maximum extent is greater than `MAX_SINGLE_OBJECT_EXTENT = 2.5 m`
- Its point count is greater than `MAX_SINGLE_OBJECT_POINTS = 15 000`

The refinement runs DBSCAN again on the cluster's points only, with `eps = CLUSTERING_EPS * REFINEMENT_EPS_FACTOR (= 0.7)` and `min_cluster_size = REFINEMENT_MIN_CLUSTER (= 200)`.

Three outcomes:

| Sub-cluster count after refinement | Action |
|------------------------------------|--------|
| 0 or 1 valid sub-clusters | Keep original cluster as-is (refinement didn't help) |
| 2 to `MAX_SUB_CLUSTERS` (= 30) | Split — assign each sub-cluster a fresh label |
| Greater than `MAX_SUB_CLUSTERS` | Keep as-is — too fragmented to trust the split |

Points that fall into noise during refinement are demoted to the global noise label `-1`.

After splitting, labels are re-renumbered contiguously again, and REST is colourised by cluster (matplotlib `tab20` colormap) for the inspection PLY.

---

## 5. Phase 2 — Cluster Classification

Each of the surviving clusters is now examined by `classify_cluster()`. The function returns one of four labels:

| Label | Effect on the cluster |
|-------|-----------------------|
| `furniture` | Removed from the structural cloud (this is the dominant outcome) |
| `door_or_wall` | Merged back into the wall cloud |
| `noise` | Discarded (added to `_noise.ply`) |
| `keep_structural` | Kept as wall-like structure, merged into walls (rare default-rule fallthrough) |

The classifier uses four independent geometric facts about each cluster.

### 5.1 Bounding-Box Facts

```
extent       = bbox_max - bbox_min
h_span       = extent[vertical_axis]
thickness    = extent.min()                        # thinnest dimension
footprint_area = product of the two horizontal extents
volume       = extent[0] * extent[1] * extent[2]
```

### 5.2 Vertical Position Facts

These three booleans express where the cluster sits in the room:

- `grounded` — bottom is in the lower 15 % of the room height
- `near_floor` — bottom is in the lower 25 % of the room height
- `reaches_ceiling` — top is in the upper 20 % of the room height

### 5.3 PCA Shape Descriptors

The 3 × 3 covariance of the cluster is eigendecomposed. With eigenvalues `l1 ≥ l2 ≥ l3`:

| Descriptor | Formula | High value indicates |
|------------|---------|----------------------|
| `linearity` | (l1 − l2) / l1 | Edge / wire / pole |
| `planarity` | (l2 − l3) / l1 | Flat surface |
| `sphericity` | l3 / l1 | Volumetric blob |
| `thickness_ratio` | √l3 / √l1 | (Low value) thin slab |

The 3rd eigenvector — the direction of smallest variance — is the cluster's "normal direction". For a wall fragment, this should be horizontal; for a flat ceiling fixture, vertical.

### 5.4 Wall-Proximity Facts

Two checks decide whether the cluster sits "near" the existing wall surfaces:

- `is_near_any_wall_plane()` — is the cluster centroid within 0.10 m of any known wall plane equation, and does its PCA thin-axis align (dot product ≥ 0.75) with that wall's normal?
- `close_to_wall_surface` — is the cluster centroid within 0.30 m of the nearest actual wall *point* (KDTree query)?

The first uses the analytical plane equations from `plane_models.npy`; the second uses the cleaned wall point cloud directly. The two are complementary: a cluster can be coplanar with an extended wall plane that has no nearby points, or close to wall points but not coplanar with any fitted plane.

### 5.5 The Decision Cascade

The classifier evaluates rules in a strict order; the first match wins.

**Rule 0 — Ceiling-attached → furniture.** If `not near_floor and not grounded`, the cluster is hanging from the ceiling: chandeliers, ceiling fans, pendant lights, ducts that the wall reclaimer didn't catch. These are always removed.

**Rule 1 — Door / wall fragment → door_or_wall.** Four independent sub-checks; any one promotes the cluster to wall. (Definitions: `is_planar = planarity > 0.35 OR thickness < 0.10 OR thickness_ratio < 0.08`. `is_tall = h_span > 0.40 * height_range`. `is_thin_slab = thickness < 0.12`. `thin_axis_is_horizontal = vertical component of thin axis < 0.40`.)

1. **Strong door signal** — planar AND tall AND thin slab AND thin-axis horizontal.
2. **Near-wall planar slab** — tall AND near a known wall plane AND planar AND **not partial-height**. The "not partial-height" guard prevents kitchen-island backs and counter walls from sneaking through.
3. **Full-height structural** — grounded AND reaches ceiling AND `h_span > 55 % of height_range` AND (planar or thin) AND `thickness ≤ 0.30 m`. The thickness bound is what distinguishes a wall from a deep cabinet.
4. **Tall thin slab close to wall** — tall AND thin slab AND within 0.30 m of a wall surface point.

**Rule 2 — Noise → discard.** Four independent sub-checks; any one demotes the cluster to noise:

1. Floating + small (`extent.max() < 0.40`) + few points (< 3 000).
2. **Person-shaped** — `0.4 < h_span < 2.0`, `footprint_area < 0.6`, `sphericity > 0.03`, not planar, < 8 000 points, and *not* grounded. People-shaped figures grounded on the floor are *not* matched here — they fall through to the furniture rule and are removed as furniture.
3. Tiny volume (< 0.01 m³) + few points (< 500).
4. Floating thin sliver (thickness < 0.03, < 2 000 points).

**Rule 3 — Furniture → remove.** Three sub-checks; any one accepts the cluster as furniture:

1. Grounded + `volume > 0.02 m³` + at least `MIN_CLUSTER_POINTS` (= 200) points.
2. Near-floor + `footprint_area > 0.15 m²` + `> MIN_CLUSTER_POINTS` points.
3. Wall-mounted (close-to-wall) + not planar + volume > 0.03 m³ + > 500 points (TVs, radiators, bulky wall-mounted units).

**Default — furniture.** Anything that survived all of the above is *still* removed. REST is the residual after RANSAC pulled out genuine structure, so the classifier's null hypothesis is "this cluster is furniture". A cluster is only kept as structural if it actively evidences itself as one.

---

## 6. Phase 3 — Applying the Classification

With each cluster labelled, the stage now writes the decisions back into the point cloud.

- **Furniture clusters** are accumulated into `rest_furniture_only` and saved to `{base}_furniture_removed.ply`. They are never added to the structural cloud.
- **`door_or_wall` clusters** are concatenated into the wall point cloud. After this step, `walls_pcd` contains the original (cleaned) walls plus all the reclaimed door / wall slabs from REST.
- **`noise` clusters** join `classified_noise` and are merged with the DBSCAN-`-1` points into `{base}_noise.ply`.
- **`keep_structural` clusters** (rare — only fired by the default-fallthrough path *if* it ever flags `keep_structural`; in the shipped code path the default returns `furniture`, so this bucket is normally empty) are also merged into walls.

The stage saves five PLYs at this point:

```
{base}_rest_clustered.ply       # REST coloured by cluster id
{base}_walls_cleaned.ply        # post-reclamation, post-door-removal, post-merge
{base}_structural_clean.ply     # floor + ceiling + walls_cleaned   (no fill)
{base}_furniture_removed.ply    # furniture-only cloud
{base}_full_segmented.ply       # floor + ceiling + walls_cleaned + REST coloured
```

`structural_clean.ply` is the "no-fill" structural snapshot — useful for diffing what gap fill changes.

---

## 7. Phase 4 — Gap Filling

Furniture removal leaves furniture-shaped *holes* in the floor, in walls (TVs, paintings, bookshelves), and even in ceilings (skylights, fans). The next stage, room segmentation, performs flood fill on a 2D grid; holes break that flood fill. Gap filling closes the holes by morphological infill on each structural surface.

### 7.1 Choose the Grid Resolution

The grid resolution `GRID_RES` is set to the **median nearest-neighbour distance** across a 5 000-point sample of the structural cloud. This makes the grid match the density of the actual scan: if the cloud is dense, the grid is fine; if sparse, the grid is coarse.

### 7.2 Fill Floor Gaps (Three Sources)

The floor receives the most aggressive fill because the area-measurement stage uses the floor mask as the room footprint.

1. **Standard plane gap fill** — `fill_plane_gaps(floor_pts, normal, GRID_RES, closing_iters=3)`.
2. **Wall-boundary extension** — `extend_floor_with_wall_boundary()`. Wall base points (lowest 20 % of each wall) are projected onto the floor plane along with the floor points themselves. Closing + binary fill produces the enclosed region; cells already covered by the floor are subtracted; the remainder is synthesised on the floor plane. This recovers floor under wall-mounted occluders and behind opaque columns.
3. **Ceiling-mask extension** — `extend_floor_with_ceiling_mask()`. Furniture occludes the floor from the scanner but rarely occludes the ceiling. Any 2D cell that has ceiling but no floor is presumed to be furniture occlusion, and floor points are synthesised at exactly the floor-plane equation (`a u + b v + c h + d = 0`, solved for `h` along the vertical axis).

All three sources push their points into a single fill list, all coloured with `FLOOR_COLOR = (0.2, 0.8, 0.2)` so they're visually distinct in the inspection cloud.

### 7.3 Fill Ceiling Gaps

`fill_plane_gaps()` runs on the ceiling cloud with `closing_iters = 3`, coloured `CEILING_COLOR = (0.8, 0.8, 0.2)`.

### 7.4 Fill Wall Gaps — Iterative RANSAC

Walls are not a single plane. The wall cloud contains many planes facing different directions, so a single morphological fill on the whole cloud would project points onto a meaningless average plane. Instead, the stage extracts wall planes one at a time:

```
remaining_wall = walls_pcd
for wall_idx in range(MAX_WALL_PLANES = 20):
    wpm, w_inliers = remaining_wall.segment_plane(...)
    if not enough inliers: break
    wall_segment = remaining_wall.select_by_index(w_inliers)
    remaining_wall = remaining_wall - wall_segment
    # DBSCAN inside this wall plane to keep only the largest cluster
    w_labels = wall_segment.cluster_dbscan(eps=DBSCAN_EPS * 0.8, min_points=10)
    wall_segment = largest_cluster_of(w_labels)
    fill = fill_plane_gaps(wall_segment_points, wall_normal, GRID_RES, closing_iters=2)
```

The DBSCAN inside the plane is critical: two parallel walls (e.g. a corridor's left and right walls) fit the same plane equation in 3D when the corridor is thin, but they are not connected. Keeping only the largest contiguous cluster prevents the morphological fill from manufacturing wall material in the empty corridor between the two real walls.

Wall fills use `closing_iters = 2` (smaller than floor / ceiling) because walls have more legitimate openings (doors, windows) that we do not want to bridge over.

### 7.5 The `fill_plane_gaps` Algorithm in Detail

Given an Nx3 set of points lying near a plane and a normal direction:

1. Build a 2D basis `(u, v)` orthogonal to the normal using `get_plane_basis`.
2. Project the points into the `(u, v)` plane (centre at the cloud centroid).
3. Build a binary occupancy grid at `GRID_RES`, padded by 3 cells on every side. If `rows × cols > 10 000 000`, abort and return no fill — this is a safety cap against pathological scans.
4. **Morphological closing** with an 8-connected structuring element, `closing_iters` iterations. This bridges pin-prick gaps inside the existing scan.
5. **Binary fill holes** — fills every enclosed region. The combination of "close then fill" is what turns a furniture-shaped hole into a solid mask.
6. The cells that are *filled but not originally occupied* form the fill mask.
7. **Oversample at 2 × resolution** with random jitter. Each fill cell becomes 4 sub-cells, each placed at `cell_origin + sub_offset + uniform_jitter[0, sub_res]`. The jitter breaks the tell-tale grid pattern that would otherwise be visible.
8. Project the 2D fill points back to 3D: `fill_3d = origin + u_coord * u + v_coord * v`.

---

## 8. Phase 5 — Density Homogenisation

Concatenating the original structural cloud and the fill cloud gives a result with **two different densities**: original-scan density in regions that had points, and oversampled fill density in regions that had been holes. Stage 4 (room segmentation) is sensitive to this — its 2D grid construction expects roughly uniform density.

The fix is a single `voxel_down_sample` at `VOXEL_SIZE = GRID_RES * 0.9`:

```
structural_filled = (structural_clean_colored + fill_pcd).voxel_down_sample(VOXEL_SIZE)
```

`GRID_RES * 0.9` is just slightly smaller than the fill grid, so the downsample collapses the oversampled fill cells back to roughly one point each, and at the same time thins original-scan regions that were denser than the fill. The result has visually uniform density everywhere, which removes a class of artefacts where the room-segmentation stage would draw spurious boundaries along the seam between original and filled regions.

---

## 9. Output Files — Full Reference

| File | Purpose |
|------|---------|
| `{base}_rest_clustered.ply` | REST with cluster colours (tab20) — visualise clusters |
| `{base}_cluster_labels.npy` | Per-point cluster id array — programmatic access |
| `{base}_classification.npy` | Dict `{cluster_id: (label, reason)}` — debugging |
| `{base}_walls_cleaned.ply` | Walls after reclamation + reclaimed door/wall merges |
| `{base}_structural_clean.ply` | Floor + ceiling + cleaned walls (no fill) |
| `{base}_structural_filled.ply` | **The handoff to room segmentation** — structural with gap fill, density-homogenised |
| `{base}_furniture_removed.ply` | Removed furniture cloud (inspection only) |
| `{base}_gap_fill_only.ply` | Only the synthesised fill points, colour-coded by surface |
| `{base}_doors_removed.ply` | Door panels stripped during wall reclamation (if any) |
| `{base}_ceiling_infra_removed.ply` | HVAC ducts / beams stripped (if any) |
| `{base}_reclaimed_doors_walls.ply` | REST clusters merged into walls (if any) |
| `{base}_noise.ply` | DBSCAN noise + classification noise, painted black |
| `{base}_full_segmented.ply` | Everything composited — the final scene preview |

The "if any" files are only written when the corresponding category is non-empty — their absence is normal.

---

## 10. Critical Defaults and Gotchas

These defaults have surprised contributors before. They are documented here so they don't surprise anyone again.

- **`CLUSTERING_EPS` is capped at 0.06 m.** On very dense scans (RANSAC threshold is small), the multiplier-of-5 rule would pull eps below the cap, but on coarse scans the cap kicks in. A cluster that "should" be one object getting fragmented usually means RANSAC threshold is unusually small.
- **The default classification is `furniture`.** A cluster that fails to match Rule 0–3 falls through to `furniture` — it is **removed**. This is intentional: REST is leftovers after RANSAC took everything that looked structural, so unidentified leftovers are most likely furniture. If genuinely structural points get removed, the diagnosis is usually that RANSAC missed them — fix RANSAC, not the classifier default.
- **The wall-reclamation safety guard.** If applying every removal (doors, ducts, partial-height furniture) would leave zero wall clusters, none of the removals are applied. Never assume `walls_cleaned.ply` had every duct stripped — check it visually for tiny scans.
- **Person-shaped detection requires `not grounded`.** A person standing on the floor is grounded. They fall through to Rule 3 (furniture) and are removed as furniture, not as noise. This is fine for the pipeline — the structural cloud is correct either way — but it explains why people sometimes appear in `_furniture_removed.ply` and not `_noise.ply`.
- **`run_pipeline.py` line 224 passes `visualize=True`.** Inside the orchestrator this opens blocking Open3D windows. For unattended overnight runs, patch to `False` or call `run_clustering` directly with `visualize=False`.
- **Wall gap fill uses fewer closing iterations** (2 vs. 3 for floor/ceiling). Real wall openings (doors, windows) are larger than the morphological kernel can bridge in 2 iterations, so they survive — exactly what we want for the room-segmentation stage.
- **Set `PIPELINE_DEBUG=1`** to see per-cluster classification reasons and per-wall fill counts. By default the stage is quiet to keep the pipeline reporter clean.

---

## 11. Diagnostic Patterns

### 11.1 "A door is being removed as furniture"

- Check `{base}_classification.npy` — what label and reason did the door's cluster get?
- Doors that meet the **strong-door signal** (planar, tall, thin, horizontal thin-axis) should hit Rule 1.1. If the door has a thick frame, the classifier may decide it isn't planar enough — try widening `is_planar` (e.g. raise the `planarity > 0.35` to a lower threshold, or relax the `thickness < 0.10`).
- Doors near a wall plane (Rule 1.2) require **planar AND not partial-height**. A double door inset behind a wall recess can fail the partial-height check; verify the door's top is within `FURNITURE_MIN_CEILING_GAP` of the ceiling.
- The wall-proximity check requires the door centroid to be within 0.10 m of a known wall plane. If the door is set back from the wall (frame depth + threshold), this can fail.

### 11.2 "Furniture is being kept as a wall"

- This only fires for clusters classified `door_or_wall`. The most common cause is **Rule 1.4** (tall + thin + close to wall): tall thin bookshelves, free-standing shelves, and screens look like wall slabs.
- The fix is usually upstream — either separate the bookshelf from the wall during scanning, or tighten Rule 1.4's `< 0.30 m` proximity bound.

### 11.3 "Gap fill is in the wrong place"

- Open `{base}_gap_fill_only.ply` and inspect it independently. Each surface's fill is colour-coded (green=floor, yellow=ceiling, blue=wall) so it's easy to identify the offending surface.
- Fill points are constrained to the fitted plane. If the plane is wrong (RANSAC fit a different surface), the fill drifts off the actual structure. Re-run RANSAC with tighter parameters or check that the input PLYs have no contamination.
- Ceiling-mask extension is sensitive to ceiling holes — if the ceiling has a giant atrium, the mask spills into the atrium region. Reduce `ceiling_closing_iters` or disable ceiling-mask extension for scans with atria.

### 11.4 "Walls have spurious bridges in fill"

- The wall-fill DBSCAN-by-plane keeps the largest cluster only. If two parallel walls have similar point counts, the "wrong" wall might win. Check `_gap_fill_only.ply` — if blue fill appears in mid-air between two parallel walls, this is the cause.
- Tightening `eps = DBSCAN_EPS * 0.8` (e.g. to 0.6) inside the wall fill loop forces tighter clustering. The trade-off is more wall planes get fragmented, so iteration count goes up.

### 11.5 "Oversized cluster splitting did nothing"

- The splitter only fires for clusters above 2.5 m extent or 15 000 points. Smaller clusters that look spread out won't trigger it.
- The splitter also bails out if the refinement produces **only 1 valid sub-cluster** (the existing cluster was already optimal at this eps) or **more than 30 sub-clusters** (the cluster fragmented into noise — likely a real connected object that DBSCAN over-segments at tighter eps).
- To force-split a stubborn cluster, lower `MAX_SINGLE_OBJECT_EXTENT` or `MAX_SINGLE_OBJECT_POINTS` to bring the cluster into the splitter's range.

### 11.6 "Wall reclamation removed a real wall"

- Real walls must satisfy `h_span ≥ 30 %` AND `reaches_floor`. A wall that starts above a railing or a half-wall fails `reaches_floor` and gets reclaimed as furniture.
- Door-panel filter requires `footprint ≤ 0.50 m²`. A genuinely narrow internal partition (e.g. between two toilet stalls) can land below this footprint and be misidentified.
- The most reliable fix is to relax `WALL_RECLAIM_HEIGHT_RATIO` (lower) or `DOOR_MAX_FOOTPRINT_M2` (lower) for scans known to contain narrow real walls.

---

## 12. Cross-Stage Interactions To Remember

- The clustering stage **assumes RANSAC ran first**. The contract file `_plane_models.npy` must exist; the stage reads `threshold`, `dbscan_eps`, `height_range`, and the wall plane equations from it. There is no fallback if it's missing.
- The clustering stage **produces the input** for the area-measurement stage. Specifically, `{base}_structural_filled.ply` is what `region_growing.py` reads. If gap fill is disabled or fails, area measurement will see the un-filled structural cloud and may drop floor coverage where furniture used to be.
- The clustering stage does **not** read normals from the input clouds. All shape analysis is done on the points directly via PCA. This means clustering still works even if upstream normals are missing or broken.
- The clustering stage is **non-interactive by design**. All `questionary` prompts live in `run_pipeline.py`. The stage is safe to call from notebooks, batch scripts, and tests with no user supervision.

---

## 13. Quick Reference — Module-Level Constants

| Constant | Default | Meaning |
|----------|---------|---------|
| `MIN_CLUSTER_POINTS` | 200 | Clusters below this become noise |
| `CLUSTERING_EPS_MULTIPLIER` | 5 | Initial REST-DBSCAN eps multiplier |
| `CLUSTERING_EPS_MAX` | 0.06 m | Hard cap on REST-DBSCAN eps |
| `CLUSTERING_MIN_POINTS` | 5 | DBSCAN min_points for REST |
| `WALL_RECLAIM_HEIGHT_RATIO` | 0.30 | A wall cluster needs 30 % room height |
| `DOOR_MAX_HORIZ_SPAN_M` | 1.5 m | Door horizontal span cap |
| `DOOR_MAX_FOOTPRINT_M2` | 0.50 m² | Door footprint cap |
| `DOOR_MIN_HEIGHT_RATIO` | 0.55 | Door must be ≥ 55 % room height |
| `CEILING_INFRA_MIN_BOTTOM_RATIO` | 0.40 | Duct bottom must be ≥ 40 % up the room |
| `FURNITURE_MIN_CEILING_GAP` | 0.40 m | Partial-height furniture top-to-ceiling gap |
| `REFINEMENT_EPS_FACTOR` | 0.7 | Tighter eps for oversized splitter |
| `REFINEMENT_MIN_POINTS` | 5 | DBSCAN min_points during refinement |
| `REFINEMENT_MIN_CLUSTER` | 200 | Min sub-cluster size |
| `MAX_SINGLE_OBJECT_EXTENT` | 2.5 m | Trigger refinement |
| `MAX_SINGLE_OBJECT_POINTS` | 15 000 | Trigger refinement |
| `MAX_SUB_CLUSTERS` | 30 | Refinement abort if too fragmented |
| `FLOOR_COLOR` | (0.2, 0.8, 0.2) | Green |
| `CEILING_COLOR` | (0.8, 0.8, 0.2) | Yellow |
| `WALL_COLOR` | (0.2, 0.4, 0.8) | Blue |

---

## 14. End-to-End Flow Summary (One-Pager)

```
Inputs (from RANSAC):
  floor.ply, ceiling.ply, walls.ply, rest.ply, plane_models.npy
        │
        ▼
[Phase 0] Wall Reclamation
  ├─ DBSCAN walls @ eps = DBSCAN_EPS * 0.5
  ├─ Keep clusters: tall enough AND reach floor
  ├─ Strip doors    (tall + narrow + tiny footprint)
  ├─ Strip ceiling infra (reaches ceiling, not floor, bottom ≥ 40% up)
  └─ Reclaim partial-height to REST (top > 0.40 m below ceiling)
        │
        ▼
[Phase 1] DBSCAN on REST
  ├─ eps = min(RANSAC_THRESHOLD * 5, 0.06)
  ├─ Drop clusters < 200 points
  └─ Split oversized clusters @ eps * 0.7
        │
        ▼
[Phase 2] Cluster Classification
  For each cluster:
    Bounding-box geometry  +  Vertical position
    PCA shape descriptors  +  Wall proximity
    │
    └─ Rule 0: ceiling-attached → furniture
    └─ Rule 1: door / wall fragment → door_or_wall
    └─ Rule 2: noise / floating debris → noise
    └─ Rule 3: furniture (default) → furniture
        │
        ▼
[Phase 3] Apply Classification
  furniture     → furniture cloud (removed)
  door_or_wall  → merge into walls
  noise         → noise cloud (discarded)
  Saves: walls_cleaned, structural_clean, furniture_removed, …
        │
        ▼
[Phase 4] Gap Filling
  Floor:    plane fill + wall-boundary extension + ceiling-mask extension
  Ceiling:  plane fill
  Walls:    iterative RANSAC + DBSCAN-per-plane + plane fill
  fill_plane_gaps:
    project → grid → close → fill_holes → oversample × 2 → jitter → unproject
        │
        ▼
[Phase 5] Density Homogenisation
  voxel_down_sample at GRID_RES * 0.9
        │
        ▼
Output:
  structural_filled.ply  →  Area Measurement (Stage 4)
```
