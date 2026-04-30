---
name: area-measurement
description: Region-growing room segmentation and per-room floor-area computation — 2D grid projection, wall-barrier construction (morphological or RANSAC lines), REST wall augmentation, flood-fill apartment interior, floor+ceiling coverage filter, watershed or bottleneck room splitting, Voronoi oversized-room fallback, alpha-shape area. Load this skill when touching `region_growing.py` or `config.py` (`SegmentationConfig`), tuning room splits (merged/over-split rooms), debugging phantom interior areas, checking why a doorway wasn't detected, understanding the pipeline Voronoi toggle (Yes/No re-run loop), or interpreting `_rooms.json` / `_room_map.png`. Consumes `_floor.ply`, `_walls_cleaned.ply`, `_structural_filled.ply`, `_rest.ply` (or `_rest_clustered.ply`), `_plane_models.npy`, optionally `_ceiling.ply` from the DBSCAN clustering stage.
---

# Area Measurement (Region Growing)

## Load this skill when

- Editing or debugging `segmentation/region_growing.py` or `segmentation/config.py`
- Two rooms merged into one, or one room was split into too many pieces
- `_rooms.json` shows a wrong number of rooms or bad per-room areas
- Phantom interior cells appear in `_room_map.png` where no floor was scanned
- A real doorway wasn't detected / a corner was misclassified as a doorway
- Tuning `wall_closing_iters`, `envelope_closing_iters`, `floor_seed_dilation`, watershed saddle, bottleneck widths, or Voronoi `oversized_room_m2`
- Switching between `"morphological"` and `"ransac_lines"` wall barriers
- Understanding the interactive Yes/No Voronoi re-run loop in `run_pipeline.py`
- Debugging outdoor/balcony handling (`ceiling_gap_enabled`, `exclude_outdoor`)

## Stage Overview

Takes the DBSCAN clustering output (cleaned walls, gap-filled structural surfaces) and performs 2D grid-based room segmentation. Computes per-room walkable floor areas and writes `_rooms.json` + `_room_map.png`. This is the **last** stage of the segmentation pipeline — its outputs are the final deliverables.

**Entry point:** `run_room_segmentation(run_folder, base_name, config=None)` in `segmentation/region_growing.py`
**Config:** `SegmentationConfig` dataclass in `segmentation/config.py` — pass `config=SegmentationConfig(...)` to override defaults, or `None` for defaults
**Called from:** `run_pipeline.py` after DBSCAN clustering; the pipeline wraps this call in an interactive Yes/No Voronoi-toggle loop (see Architecture Notes)
**Standalone:** the `if __name__ == "__main__":` block (line 1947) has hardcoded Windows paths — debug only

**Inputs (read by `_load_inputs`):**

| File | Role | Required |
|------|------|----------|
| `{base_name}_floor.ply` | Raw floor from RANSAC | required |
| `{base_name}_walls_cleaned.ply` | Cleaned walls from DBSCAN stage | required |
| `{base_name}_plane_models.npy` | `threshold`, `height_range`, wall plane equations | required |
| `{base_name}_structural_filled.ply` | Gap-filled floor (preferred source of floor points) | optional but preferred |
| `{base_name}_rest.ply` | REST points for wall augmentation | optional |
| `{base_name}_rest_clustered.ply` | Fallback for `_rest.ply` (same points, colored) | optional |
| `{base_name}_ceiling.ply` | Coverage signal + ceiling-gap detection (when `ceiling_gap_enabled=True`) | optional |

**Floor loading is not just "raw floor" — it's a hybrid.** When `_structural_filled.ply` exists, `_load_inputs` extracts the floor-height slice from it (cells where `|height − floor_median| < threshold × 4`). If that file has colors, only the green-colored cells (floor color from clustering) are kept. The extracted "filled floor" points are then **vstacked with the raw `_floor.ply`** — both contribute. This matters for grid resolution (denser floor → finer grid) and flood-fill seeding.

## Pipeline Flow

1. **Load inputs** — hybrid floor (raw + filled), walls, plane_models metadata
2. **Auto-detect vertical axis** — whichever of X/Y/Z has the smallest min/max range (raw, not percentiled)
3. **Build 2D grids** — project floor + walls to horizontal plane; ceiling is deliberately **not** included in the envelope
4. **Construct wall barriers** — `"morphological"` (default) or `"ransac_lines"`
5. **Augment walls from REST** — detect full-height columns RANSAC missed, filter thick furniture blobs and wall-extension shelves
6. **Flood-fill apartment interior** — seeded by dilated floor grid, through envelope minus walls
7. **Floor+ceiling coverage filter** — remove cells farther than `floor_coverage_max_dist_m` from **any floor OR ceiling** point (ceiling is a reliable secondary signal since it's rarely occluded)
8. **Ceiling-gap detection** — only if `ceiling_gap_enabled=True`; flags balcony / terrace barriers
9. **Label connected components** (`connectivity=4` default)
10. **Split rooms** — `"watershed"` OR bottleneck+Voronoi pipeline (both controlled together by `room_split_mode`)
11. **Post-process** — fill internal holes per region, filter regions below `min_room_area_m2`
12. **Compute areas** — alpha-shape preferred, grid fallback, convex-hull last resort
13. **Exclude outdoor rooms** if `exclude_outdoor=True`
14. **Save outputs** — `_rooms.json` + 3-panel `_room_map.png`

## Grid Construction

### Auto grid resolution
Computed from **floor point density** on a random 5000-point sample: median k=2 nearest-neighbor distance, clamped to `[0.005, 0.10] m`. Small run-to-run variation is normal because the sample is random.

### Structural envelope
- **Only floor + wall points** are projected to 2D (no ceiling in the envelope)
- Grid origin = `structural.min() - pad`, pad = `grid_res × 5`
- Binary closing with **8-connectivity**, `envelope_closing_iters=5` iterations
- `binary_fill_holes` seals the interior

### Floor grid
Raw hybrid-floor points rasterized to the grid — this drives the flood-fill seed (dilated by `floor_seed_dilation=3` cells, 8-connectivity).

### Wall barrier (morphological mode — default)
Specifically **4-connectivity** for both closing and erosion (not 8-conn):

1. Rasterize wall points
2. `binary_closing` with `wall_closing_iters=2` — bridges gaps ~4 cells
3. If `wall_erosion_iters > 0`: erode the closed mask, then **OR the raw wall grid back in** (`wall_barrier = eroded | wall_grid`). This guarantees raw wall cells are always barriers even when erosion chips the edges.
4. If `wall_erosion_iters == 0`: skip erosion, use closed mask directly

The erosion step is what lets doorways stay passable — closing bridges them, then erosion re-opens them while the raw-cell OR keeps the original wall line intact.

## Wall Barrier Construction (Two Modes)

### Mode 1: `"morphological"` (default)
As described above in "Wall barrier" — fast, but produces thicker barriers and can close doorways if `wall_closing_iters` is raised above 2.

### Mode 2: `"ransac_lines"` — Approach A
Uses RANSAC plane equations from the previous stage to build precise 1-cell-wide line barriers.

1. **Load/reconstruct wall segments** (`_load_wall_segments`) — tries `wall_segments.npy`, falls back to re-clustering wall points by nearest plane equation (point-to-plane distance < `wall_reassign_max_dist_factor × threshold`)
2. **2D RANSAC line fitting** (`_fit_2d_line_segments`) — iterative 2D RANSAC with PCA refinement (rho-theta parameterization); `wall_line_ransac_residual_m = 0.03`, `wall_line_min_points = 20`, `wall_line_min_length_m = 0.3`
3. **Gap analysis** (`_detect_and_close_wall_gaps`) — detect gaps between co-linear endpoints:
   - Gaps `< wall_gap_close_max_m` (0.5 m) → scan artifacts, **close them**
   - Gaps 0.5–1.2 m → doorways, **leave open**
   - Co-linearity: angle `< 15°`, perpendicular distance `< 0.15 m`
4. **Rasterize** via Bresenham (`_draw_line_segments_on_grid`) → 1-cell-wide barriers
5. **Dilate by 1** if `grid_res > 50 mm` (preserves connectivity at coarse resolutions)

### REST Wall Augmentation (runs in both modes)
`augment_wall_barrier_from_rest` detects wall-like columns in REST points and adds them to the wall barrier:

1. For each grid cell, require REST points spanning from floor zone (bottom 15%) to ceiling zone (top 15%), AND spanning `≥ rest_wall_min_height_coverage` (default 0.8 from config) of floor-to-ceiling height, AND ≥3 points
   - Note: the function's own signature default is `min_height_coverage=0.6` — the pipeline overrides to 0.8 via config
2. **Morphological opening** (2 iters, 4-conn) removes thick blobs → keeps only thin line-like structures
3. **Extension filter**: for each remaining component, check which sides have adjacent existing wall cells. Keep only components with wall on:
   - **opposite sides** (left+right OR top+bottom) — real through-wall gaps, OR
   - **3+ sides** — surrounded by walls, also kept
   - Components isolated from walls, or with wall on only one/two adjacent sides, are removed (treated as shelves/furniture against a wall)

The extension filter is what prevents shelves, coat-hooks, and bookcases pushed against a wall from being merged into the barrier.

## Apartment Interior (Flood-Fill)

```
floodable = envelope_filled & ~wall_barrier
floor_seed = binary_dilation(floor_grid, 8-conn, floor_seed_dilation=3)
label floodable using 8-connectivity → components
apartment_interior = union of components that overlap floor_seed
```

Components that don't touch the floor seed (exterior spaces, isolated cavities) are discarded.

## Floor + Ceiling Coverage Filter

After flood-fill, cells far from any scanned floor OR ceiling point are removed. This is the **phantom-interior eliminator** — flood-fill can reach cells that were never scanned (e.g. behind furniture in an untouched corner).

```
coverage_iters = round(floor_coverage_max_dist_m / grid_res)
floor_coverage   = dilate(floor_grid,   8-conn, coverage_iters)
ceiling_coverage = dilate(ceiling_grid, 8-conn, coverage_iters)   # if _ceiling.ply exists
structural_coverage = floor_coverage | ceiling_coverage
apartment_interior = apartment_interior & structural_coverage
```

**Ceiling is used here as a secondary signal** because it's rarely occluded by furniture, so it's a reliable "cell belongs to a real room" hint even when floor points are missing under furniture. Set `floor_coverage_max_dist_m = 0` to disable this filter entirely.

## Room Splitting

Controlled by `room_split_mode`: `"watershed"` or `"bottleneck"` (default).

> **⚠ Default behavior**: `room_split_mode="bottleneck"` + `bottleneck_enabled=False` (the current defaults) means **no doorway splitting runs at all** — `_detect_bottlenecks` prints "Bottleneck detection: DISABLED" and returns unchanged. The only room-splitting that happens is Voronoi for oversized rooms (`voronoi_enabled=True`, `oversized_room_m2=50`). See "Effective defaults" below.

### Approach A: `"watershed"`
Distance-transform watershed with saddle filtering.

1. Distance transform from walls/barriers (metres per cell)
2. Room seeds at local maxima; suppress peaks within `watershed_min_marker_dist_m = 0.8 m`
3. Watershed on inverted distance transform
4. **Saddle depth filtering** — merge regions connected by wide passages:
   - For each pair of adjacent regions, compute `saddle_depth` = max distance-transform value along their boundary
   - `ratio = saddle_depth / max_peak_depth`
   - **Merge** if `saddle_depth > watershed_saddle_max_m` (0.6 m) OR `ratio > watershed_saddle_ratio` (0.35) → passage is wide, not a doorway
   - **Keep boundary** otherwise (narrow = doorway)
   - Union-Find resolves transitive merges
5. Filter regions smaller than `watershed_min_room_area_m2` (1.5 m²) into largest neighbor

### Approach B: `"bottleneck"` + Voronoi oversized-split (default)
Two-phase pipeline, both phases gated by their own flag:

**Phase 1 — Bottleneck detection** (`_detect_bottlenecks`, only runs if `bottleneck_enabled=True`):

1. Erosion iters computed from grid_res: `iters = round(width / (2 × grid_res))` (erosion closes from both sides)
2. For each region, try erosion from `min_erosion` to `max_erosion` (corresponding to `bottleneck_min_width_m` → `bottleneck_max_width_m`)
3. Pick the erosion iter that produces the most valid fragments
4. **Voronoi partition**: assign each cell in the region to the nearest fragment by distance transform (replaces older dilation-reconstruction which collapsed when fragments overlapped)
5. Extract 1-cell-wide boundaries between adjacent Voronoi regions via 4-conn neighbor shifts
6. **Validate as doorway** (`_validate_neck_as_doorway`):
   - Aspect ratio `≤ bottleneck_max_aspect_ratio` (6.0) — doorways are compact, corners are elongated
   - Wall-flanking: ≥ 1 wall barrier cell within `bottleneck_wall_search_m` (0.3 m) on both sides
   - Multi-region partitions: just check for any nearby wall cells
7. Only validated doorways become barriers

**Phase 2 — Voronoi oversized-room split** (`_split_oversized_rooms`, only runs if `voronoi_enabled=True`):
- Rooms larger than `oversized_room_m2` (50 m²) are eroded up to `voronoi_max_erosion` iterations to find fragments
- Same Voronoi partition as Phase 1
- No doorway validation — arbitrary boundaries are acceptable here because the alternative is a single oversized room

### Effective defaults (current config)
With `room_split_mode="bottleneck"`, `bottleneck_enabled=False`, `voronoi_enabled=True`:

- **Phase 1 is disabled** → no doorway-based splits
- **Phase 2 runs** → oversized rooms (>50 m²) get Voronoi-split
- Apartments where all rooms are <50 m² end up as **one region per flood-fill component** (unless wall barriers already separate them)

To enable doorway splitting, set **both** `room_split_mode="bottleneck"` AND `bottleneck_enabled=True`. Or switch to `room_split_mode="watershed"`.

## Area Computation

Per room, three methods (best available is chosen):

### 1. Alpha-shape (preferred)
1. Convert grid cells to 2D points at cell centers
2. Adaptive alpha: `median k=6 NN distance × 3.0` (sampled from up to 2000 points)
3. Delaunay triangulation
4. Keep triangles with `circumradius < alpha`
5. Sum triangle areas (Heron's formula)

### 2. Grid area (fallback)
`cell_count × grid_res²` — used only when alpha-shape returns 0.

### 3. Convex hull (last resort)
If Delaunay raises an exception, `ConvexHull(points).volume` (2D = area).

Selection: `final_area = alpha_area if alpha_area > 0 else grid_area`. Both are kept in the JSON as `area_alpha_m2` / `area_grid_m2` for diagnostics.

## Outdoor Room Flagging

Only runs when `ceiling_gap_enabled=True` **and** ceiling points exist:

```
ceiling_in_room / total_room_cells = ceiling_ratio
is_outdoor = ceiling_ratio < 0.5
```

Rooms where less than 50% of cells overlap ceiling coverage are flagged outdoor. If `exclude_outdoor=True` (default), they're dropped from the final output but their area is still accounted for in `outdoor_area_m2` in the JSON.

## SegmentationConfig Parameters

| Parameter | Default | Purpose |
|-----------|---------|---------|
| **Room filtering** | | |
| `min_room_area_m2` | 0.5 | Discard regions smaller than this |
| **Wall barrier morphology (4-connectivity)** | | |
| `wall_closing_iters` | 2 | Bridges gaps ~4 cells; 3 closes doorways |
| `wall_erosion_iters` | 1 | Re-opens gaps to keep doorways passable |
| `connectivity` | 4 | 4 or 8 for region labeling |
| **Structural envelope (8-connectivity)** | | |
| `envelope_closing_iters` | 5 | Seals the building outline |
| `floor_seed_dilation` | 3 | Grow floor seed to reach all rooms |
| **Floor/ceiling coverage constraint** | | |
| `floor_coverage_max_dist_m` | 0.5 | Remove interior cells farther than this from floor/ceiling; 0 = disabled |
| **REST wall augmentation** | | |
| `rest_wall_min_height_coverage` | 0.8 | Min height span as fraction of floor-to-ceiling |
| **Ceiling-gap detection** | | |
| `ceiling_gap_enabled` | False | Detect balconies/terraces (no ceiling) |
| `ceiling_dilation` | 3 | Grow ceiling coverage grid |
| `exclude_outdoor` | True | Drop outdoor rooms from output |
| **Bottleneck detection** | | |
| `bottleneck_enabled` | **False** | Disabled: L-shaped rooms were falsely split at the elbow |
| `bottleneck_min_width_m` | 0.5 | Narrowest passage to consider |
| `bottleneck_max_width_m` | 1.2 | Widest doorway to split on |
| `bottleneck_wall_search_m` | 0.3 | Search radius for flanking walls |
| `bottleneck_max_aspect_ratio` | 6.0 | Reject elongated necks (corners); doorways ~9:1, corners ~1:1 |
| **Voronoi fallback** | | |
| `voronoi_enabled` | **True** | Splits oversized rooms; toggleable via pipeline Yes/No prompt |
| `oversized_room_m2` | 50.0 | Trigger threshold |
| `voronoi_max_erosion` | 15 | Max erosion iterations to find fragments |
| **Wall barrier mode** | | |
| `wall_barrier_mode` | `"morphological"` | `"morphological"` or `"ransac_lines"` |
| **RANSAC line parameters** | | |
| `wall_reassign_max_dist_factor` | 2.0 | × threshold for point-to-plane dist |
| `wall_line_ransac_residual_m` | 0.03 | 2D RANSAC inlier threshold |
| `wall_line_min_points` | 20 | Min points to fit a line |
| `wall_line_min_length_m` | 0.3 | Discard short segments |
| `wall_gap_close_max_m` | 0.5 | Close gaps smaller than this |
| `wall_gap_doorway_min_m` | 0.5 | Min gap for doorway classification |
| `wall_gap_doorway_max_m` | 1.2 | Max gap for doorway |
| **Room splitting mode** | | |
| `room_split_mode` | `"bottleneck"` | `"bottleneck"` or `"watershed"` (and see warning above about the flag interaction) |
| **Watershed parameters** | | |
| `watershed_saddle_max_m` | 0.6 | Max distance-transform at boundary |
| `watershed_saddle_ratio` | 0.35 | Max saddle/peak ratio to keep boundary |
| `watershed_min_marker_dist_m` | 0.8 | Suppress nearby distance-transform peaks |
| `watershed_min_room_area_m2` | 1.5 | Merge tiny watershed regions |

## Output Files

| File | Contents |
|------|----------|
| `_rooms.json` | Per-room: area, centroid, bbox, outdoor flag; apartment totals; grid resolution; config |
| `_room_map.png` | 3-panel: final room map / diagnostic envelope / barrier breakdown |

### JSON Structure
```json
{
  "apartment": "scan_name",
  "total_floor_area_m2": 85.42,
  "indoor_area_m2": 78.21,
  "outdoor_area_m2": 7.21,
  "n_rooms": 5,
  "grid_resolution_m": 0.035,
  "rooms": [
    {
      "room_id": 1,
      "region_label": 3,
      "area_m2": 22.35,
      "area_grid_m2": 22.10,
      "area_alpha_m2": 22.35,
      "is_outdoor": false,
      "centroid": [1.234, 5.678],
      "bbox_min": [0.1, 0.5],
      "bbox_max": [5.3, 4.8],
      "width_m": 5.2,
      "depth_m": 4.3
    }
  ]
}
```

## Troubleshooting

### Symptom — Two rooms are merged into one
**Cause:** Wall barrier is incomplete between them, or bottleneck splitting isn't running.
**Solution:**
- First check: are you on the effective defaults? `bottleneck_enabled=False` means no doorway splits. Switch to `room_split_mode="watershed"` OR set `bottleneck_enabled=True`
- Verify REST wall augmentation picked up the missing wall: look for the "REST wall augmentation: N new wall barrier cells added" line in stdout
- Try `wall_barrier_mode="ransac_lines"` — cleaner 1-cell barriers than morphological
- For watershed: if the passage between rooms is wide (saddle > 0.6 m), it gets merged. Lower `watershed_saddle_max_m` (0.6 → 0.4) or `watershed_saddle_ratio` (0.35 → 0.25)

### Symptom — One room is split into many small pieces
**Cause:** Wall barrier is over-closing, or bottleneck erosion is finding phantom necks.
**Solution:**
- `wall_closing_iters=2` is default; 3+ often closes doorways — roll back to 2
- Ensure `wall_erosion_iters ≥ 1` so closing gets re-opened at doorways
- For `ransac_lines`: `wall_gap_close_max_m=0.5` may close real doorways — try 0.3
- For bottleneck: L-shaped rooms can split at the elbow. Current default `bottleneck_enabled=False` is this bug's mitigation — re-enabling reintroduces it

### Symptom — Phantom interior: `_room_map.png` shows rooms where no floor was scanned
**Cause:** Flood-fill reached cells far from any scanned point; the coverage filter didn't catch them.
**Solution:**
- Lower `floor_coverage_max_dist_m` (0.5 → 0.3) to tighten the filter
- Verify `_ceiling.ply` is present — the filter uses **floor OR ceiling** as coverage signal, so missing ceiling halves the useful area
- Check grid resolution: very coarse grids (0.10 m) only give `0.5 / 0.10 = 5` dilation iterations, which may not reach real floor in sparse scans

### Symptom — Real doorway not detected as passage
**Cause:** Depends on split mode.
**Solution:**
- **Watershed**: passage has a deep saddle (wide gap). Lower `watershed_saddle_max_m` or `watershed_saddle_ratio`
- **Bottleneck**: check `bottleneck_enabled=True` first. Passage wider than `bottleneck_max_width_m` (1.2 m) is rejected. Elongated necks fail `bottleneck_max_aspect_ratio=6.0`; raise to 10 if your corridors are very long

### Symptom — Room area seems wrong
**Cause:** Alpha-shape and grid-area disagreeing signals irregular boundaries.
**Solution:**
- Compare `area_alpha_m2` vs `area_grid_m2` in the JSON — large gap means jagged room outline
- Open `_room_map.png` — the diagnostic panel shows envelope, floor seed, and barrier overlays, so you can see which side the error is on
- At coarse grid resolutions (~0.10 m), alpha radius = `median_nn × 3 ≈ 0.3 m` — can eat small rooms. Reduce `alpha_multiplier` (not currently exposed in config) or fall back to grid area explicitly

### Symptom — Balcony / terrace included in room area
**Cause:** `ceiling_gap_enabled` is False by default (focus on walkable area).
**Solution:**
- Set `ceiling_gap_enabled=True` and make sure `_ceiling.ply` is present
- Ensure `exclude_outdoor=True` (default) so flagged outdoor rooms are dropped from the final JSON
- The outdoor threshold is `ceiling_ratio < 0.5` — not exposed in config; if you need a different cutoff, modify `_compute_room_areas` line 1459 directly

### Symptom — No rooms found / "Interior cells: 0"
**Cause:** Flood-fill seed (floor grid) didn't overlap any floodable region — usually because `envelope_closing_iters=5` wasn't enough to seal the building outline and flood leaked to the exterior.
**Solution:**
- Increase `envelope_closing_iters` (5 → 8) — seals wider gaps
- Increase `floor_seed_dilation` (3 → 5) — seed reaches more cells
- Check `_room_map.png` envelope panel — if the envelope has holes in the outline, closing isn't strong enough
- Check the hybrid-floor step: if `_structural_filled.ply` has no green points (e.g. lost colors), the extracted floor may be too sparse

### Symptom — Oversized room (>50 m²) not getting Voronoi-split
**Cause:** `voronoi_enabled` is False, OR `voronoi_max_erosion` ran out before finding fragments.
**Solution:**
- Check config (`voronoi_enabled` defaults to True, but scoped config may differ)
- Increase `voronoi_max_erosion` (15 → 25) for very large rooms or very fine grids
- Lower `oversized_room_m2` (50 → 30) to trigger on smaller rooms
- Use the pipeline's Yes/No prompt — toggling Voronoi from the prompt flips the flag and re-runs this stage

## Pipeline Voronoi Toggle (`run_pipeline.py`)

After each storey's Region Growing completes, the room map PNG opens in the OS image viewer and the user is prompted "Satisfied with the result?". Selecting "No" re-runs this stage with `voronoi_enabled` flipped to the opposite state. The loop repeats until "Yes — accept". This eliminates the need to manually edit `config.py` to experiment with Voronoi. The toggle only flips `voronoi_enabled`; it does not change `room_split_mode`, `bottleneck_enabled`, or any other parameter.

## Architecture Notes

### Inter-stage contract
- `_plane_models.npy` (from RANSAC) provides `threshold`, `height_range`, and the `wall_planes` list. See `ransac` skill for the write side.
- `_walls_cleaned.ply` comes from the DBSCAN clustering stage (after Phase 0 wall reclamation). See `dbscan-clustering` skill.
- `_structural_filled.ply` comes from DBSCAN's Phase 2 gap filling — its color encoding (green = floor) is what lets us separate the floor slice from the rest.
- `_rest.ply` / `_rest_clustered.ply`: either is acceptable input; colors are stripped before use.

### Default behavior is "Voronoi-only splitting"
With the shipped defaults (`bottleneck_enabled=False`, `voronoi_enabled=True`, `room_split_mode="bottleneck"`), the only room-splitting that actually runs is Voronoi on rooms >50 m². Doorway splitting is dormant unless explicitly re-enabled. This was a deliberate trade-off because bottleneck detection was splitting L-shaped rooms at the elbow — a common false positive. The watershed mode is the more actively-developed alternative if you need doorway-based splits.

### Stale comment in `config.py`
Line 47 currently reads:
```python
voronoi_enabled: bool = True    # disabled: arbitrary boundaries hurt accuracy
```
The value is `True` but the comment says "disabled". The comment is stale and should be rewritten to reflect current behavior (e.g. "enabled as default; splits rooms >50 m²; toggleable via run_pipeline.py prompt"). Similarly, line 61 (`wall_gap_doorway_max_m`) is missing its trailing `#` comment while nearby fields have one.

### Vertical axis detection is raw min/max
Unlike the clustering stage (which uses 2nd/98th percentiles), this stage uses raw `max() - min()` per axis to pick vertical. Can be sensitive to outlier points in `_floor.ply` / `_walls_cleaned.ply`. If your coordinate system produces an unexpected vertical axis, check for spurious far-away points in the inputs.

### Cross-references
- RANSAC outputs and `plane_models.npy` schema: see `ransac` skill
- Wall-specific heuristics (before this stage): see `wall-detection` skill
- Storey-split logic (runs before RANSAC in multi-storey scans): see `storey-detection` skill
- Source of `_walls_cleaned.ply` and `_structural_filled.ply`: see `dbscan-clustering` skill
- Initial cloud preparation: see `preprocessing` skill and `file-handling` skill
