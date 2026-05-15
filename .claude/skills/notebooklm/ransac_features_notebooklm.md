# RANSAC Stage — Key Features for Detecting Walls, Furniture, and Wall-Attached Furniture

Source document for NotebookLM. Verified against `ransac/pipeline.py` (2721 lines), `ransac/run.py`, `ransac/run_ransac_only.py`, and `ransac/evaluate.py` on 2026-05-03.

---

## 1. Adaptive Foundations (apply to every detection step)

These features run once at the start of `process_single_storey()` and tune everything downstream.

- **Adaptive thresholds from cloud spacing.** `RANSAC_THRESHOLD = min(mean_kNN) + std(mean_kNN)`; `DBSCAN_EPS = RANSAC_THRESHOLD × 10`. No manual tuning per scan. Persisted in `*_plane_models.npy` and reused verbatim by downstream stages.
- **Normal quality gate** (5 probe planes on a 50k subsample). Sets the global `INLIER_NORMAL_ALIGNMENT` on a linear ramp:
  - ≥ 80 % pass-rate → 0.50 (clean LiDAR)
  - 40–80 % → 0.15 → 0.50 (linear)
  - 20–40 % → 0.0 → 0.15 (linear)
  - < 20 % → 0.0 (effectively disabled)
- **Adaptive roughness scaling.** When `avg_pass < 0.65`, `roughness_max` is auto-multiplied by `1.0 + 0.8 × (1 − avg_pass / 0.65)` — reaches ~1.55× at 41 % pass, ~1.80× at 20 %. Compensates for Gaussian-splat / noisy-normal data.
- **Auto vertical-axis detection.** Vertical = axis with smallest point range. Never hardcoded to Z.
- **Normal-based candidate pre-separation.** Points are split into floor / ceiling / wall / other buckets *before* RANSAC, using the vertical component of each normal. Walls cannot be fitted to floor points and vice versa.

---

## 2. Wall Detection — Multi-Pass + Recovery

### 2.1 Three progressive passes

| Pass | Height span ≥ | Strategy |
|------|---------------|----------|
| 1 — strict   | 60 % | Standard RANSAC, dominant planes first |
| 2 — medium   | 45 % | **Azimuth-binned RANSAC** (15° bins, max 5 planes/bin) — finds small walls perpendicular to large ones |
| 3 — relaxed  | 35 % | Same azimuth binning, max 3 planes/bin |

A cluster qualifies as a wall only if: height span ≥ pass threshold, reaches floor *or* ceiling (15 % anchor margin), width ≥ 0.3 m, and the surface is planar.

### 2.2 Why azimuth binning matters

Standard RANSAC is a dominant-plane finder: in a room with one large wall and one small perpendicular wall, the small wall's points end up scattered as noise among the large wall's inliers. Binning points by their normal's horizontal direction (15° bins, opposing normals folded together) puts perpendicular walls into different bins, so each can be found independently.

### 2.3 Recovery mechanisms

These catch walls RANSAC misses outright:

- **Iterative point recovery** — reclaims points within `threshold × 2`, KDTree radius 0.18 m, up to 5 iterations. Final pass uses 0.18 × 0.7 = 0.126 m (tighter) to avoid pulling in furniture.
- **L-wall adjacency sweep** (`detect_adjacent_walls`) — searches nearby points with perpendicular normals (|cos| < 0.50). `edge_search_radius = 0.40` after pass 1, `0.50` after pass 3. Relaxed width = `MIN_WALL_WIDTH × 0.5 = 0.15 m` to catch short L-edges.
- **Small wall recovery** — partition walls / sliding doors with as few as 50 points, but stricter geometry: max thickness 0.15 m, height span ≥ 45 %.
- **Spatial cluster recovery** — bypasses RANSAC. DBSCAN with `eps = threshold × 5.0`, then planarity check using **adaptive thresholds** that interpolate between noisy and clean cases:
  - planarity 0.50 (noisy) ↔ 0.70 (clean)
  - thickness 0.20 m (clean) ↔ 0.15 m (noisy)
- **Local ceiling reference system** (`find_local_ceiling`) — for sub-room walls under dropped ceilings (factories, lofts, farmhouses). Probes for a local ceiling near the wall's top (xy-pad 1.0 m, height tolerance 0.5 m, ≥ 30 horizontal points with ≥ 0.5 m spread). Wall height span is then revalidated against the **local** floor-to-ceiling range using `span_ratio = 0.60`. A 2.5 m wall under a 2.8 m dropped ceiling passes at ~89 % span.
- **REST cluster wall extraction** — runs RANSAC *inside* large composite clusters (≥ 1000 pts, DBSCAN eps = `threshold × 8.0`) to peel off planar wall layers (up to 3 per cluster). Used when wall + nearby furniture form a single big cluster that fails spatial-cluster recovery's planarity test.
- **Coplanar cluster merging** — Union-Find with 2 m centroid threshold, reunites fragments split by DBSCAN into the same plane.
- **Quarantine mechanism** — after 5 consecutive RANSAC rejections, quarantined points are returned to the candidate pool, breaking deadlocks where RANSAC keeps fitting the same bad surface.

---

## 3. Furniture Filters — Six Layers

Filters run in sequence; order matters because earlier filters remove obvious cases so later filters have fewer false positives.

| # | Filter | Mechanism | What it catches |
|---|--------|-----------|-----------------|
| 1 | **Thickness filter** (`split_thick_walls`) | Find largest gap in signed point-to-plane distances (10–90 % percentile range). Split into two layers, validate each. Re-fit RANSAC on kept layers. | Wall+cabinet composites > 0.25 m thick |
| 2 | **Wall-attached furniture extraction** (`furniture_extraction`) | DBSCAN inside each accepted wall (`eps = DBSCAN_EPS × 0.7`). "Definitely wall" sub-clusters reach floor/ceiling (20 % margin) AND span ≥ 50 %. Remaining sub-clusters: if connected (< 0.25 m) AND small (< 800 pts), keep as wall fragment; else extract as furniture. | Protrusions, fixtures, attached cabinets stuck to walls |
| 3 | **Parallel furniture filter** | Surfaces parallel (\|cos\| > 0.85) and 0.10–1.0 m from a taller/wider wall. Two modes: height-based (span ratio < 0.70) and width-based (ratio < 0.50, width < 1.5 m, distance ≥ 0.30 m). **Sub-room escape clause:** spans ≥ 1.8 m AND reaches floor → kept (legitimate room divider). | Counters, cabinets, wardrobes standing 0.3–0.8 m in front of a real wall |
| 4 | **Horizontal cap filter** | Only acts on walls that don't reach the ceiling. Looks for ≥ 15 horizontal-normal points (\|n_v\| > 0.6) within 0.30 m of the wall's top edge (top = 97th percentile). | Furniture with flat tops sitting below the ceiling |
| 5 | **Ceiling fixture filter** | Reaches ceiling but NOT floor + span < 80 % → ceiling fixture. Reaches NEITHER → floating object. | Chandeliers, light rails, ducts, hanging decor, scanned people |
| 6 | **Surface roughness filter** | Mean \|point-to-plane\| distance vs. `roughness_max = 0.045 m` (auto-scaled up for noisy normals). Real walls ~ 0.01–0.02 m; non-planar objects ~ 0.05–0.15 m. | Most fundamental discriminator — does not depend on neighborhood, only on whether the surface IS a plane |

Filters 4 and 5 (and a re-run of 3 and 6) execute in the **post-pipeline section of `process_single_storey`**, after `extract_walls()` returns. This means they also clean up any walls added by post-pipeline spatial-cluster recovery.

---

## 4. Wall-Attached Furniture — Targeted Mechanisms

The pipeline has explicit defenses against furniture stuck to walls. In order of which is most decisive:

1. **Furniture extraction DBSCAN inside each wall** (filter #2) — the most direct mechanism. Carves disconnected protrusions out of accepted wall planes by sub-clustering with a tighter eps.
2. **Thickness splitter** (filter #1) — when a wall and a cabinet have been fitted as a single thick plane, finds the gap and separates them.
3. **Parallel furniture filter** (filter #3) — handles standoff furniture (counters, shelves, wardrobes 0.3–0.8 m in front of the actual wall).
4. **Horizontal cap filter** (filter #4) — flags furniture that has a horizontal top below the ceiling.
5. **Roughness filter** (filter #6) — catch-all when geometry alone tricks the others.
6. **Recovery radius tightening** — final iterative recovery uses `0.18 × 0.7 = 0.126 m` instead of `0.18 m` to avoid absorbing furniture during the last point-reclamation pass.

---

## 5. Output Contract (inter-stage handoff)

`*_plane_models.npy` is the only contract between RANSAC and the downstream DBSCAN / region-growing stages. It contains:

```python
{
    'floor_planes':   [(plane_eq, n_points), ...],
    'ceiling_planes': [(plane_eq, n_points), ...],
    'wall_planes':    [(plane_eq, n_points), ...],
    'threshold':     RANSAC_THRESHOLD,   # reused verbatim downstream
    'dbscan_eps':    DBSCAN_EPS,         # reused verbatim downstream
    'height_range':  WALL_HEIGHT_RANGE,
}
```

Plus four PLYs: `_floor.ply`, `_ceiling.ply`, `_walls.ply`, `_rest.ply`, and a colored `_segmented.ply`.

---

## 6. Health Check (`evaluate_ransac`)

After the run, `evaluate.py` grades the result:

- **FAIL** — `n_wall == 0` OR `n_floor == 0` OR `height_range < 1.5 m`
- **WARN** — 0 < wall_planes < 3, OR walls exist but 0 wall_planes saved, OR `n_ceiling == 0`, OR `rest_ratio > 0.70`, OR `height_range > 6.0 m`
- **PASS** — none of the above

Used by `run_pipeline.py` as an advisory gate before the user is asked to continue to clustering.
