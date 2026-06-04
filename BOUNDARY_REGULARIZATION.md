# Boundary Regularization

A comprehensive guide to how room outlines emitted by region-growing are
reduced from ~430 staircase-jagged vertices per scan down to ~150 corner-
preserving vertices — while keeping per-room area accurate to within 2 %.

This document explains the **why** behind each stage of
`segmentation/boundary_simplify.py`, the algorithms behind it, and the
trade-offs that shaped the design.

---

## 1. The problem

Stage 4 of the pipeline (`segmentation/region_growing.py`) segments a 2D
binary grid mask of the floor into rooms, then traces each room's outline
with `skimage.measure.find_contours`. The resulting polygon is faithful to
the grid mask but visually noisy:

```
Original boundary (find_contours output):                  Goal:
                                                           
        ┌─┐ ┌─┐ ┌──┐                                            ┌──────┐
        │ └─┘ └─┘  │                                            │      │
       ┌┘         ┌┘                                            │      │
       │         ┌┘                                             │      │
       │        ┌┘                                              │      │
       └────────┘                                               └──────┘

       113 vertices for a single rectangle                  4 vertices
```

Two artifacts dominate this input:

- **Staircase**: where a horizontal wall does not align with the underlying
  grid rows, `find_contours` emits a zigzag of 1-cell axis-aligned segments
  alternating with 1-cell diagonals. About **50 % of edges** end up at 45°
  even when every real wall in the room is axis-aligned.
- **Sub-pixel wiggle**: even a perfectly horizontal wall has its contour
  points alternating between two parallel rows offset by `grid_res`,
  producing two near-parallel sub-walls separated by ~10 cm rather than
  one consolidated line.

The goal is to deliver one vertex per *real* corner while preserving any
genuinely curved wall (a circular bay, a rounded counter).

---

## 2. Why the simple approaches don't work

Before settling on the current algorithm, we evaluated each of these and
ruled them out:

### 2.1 Douglas-Peucker (RDP) alone

RDP drops any vertex whose perpendicular distance to the chord between its
neighbors is less than ε. Two pitfalls:

- **Each staircase step is *below* ε individually**. At grid_res ≈ 10 cm and
  the recommended floor of ε ≈ 5 cm, every micro-step survives because its
  deviation from the chord is sub-ε. Bumping ε to 25–40 cm collapses
  staircases but starts eating real 20-cm jogs and produces 9–20 % area
  drift — silent corruption.
- **No global awareness**. RDP cannot detect that two adjacent staircase
  segments should both lie on a *third* line (the true wall), only that
  one vertex sits between its two neighbors.

### 2.2 Manhattan snap

Snap classifies edges as "near-axis-aligned within `snap_deg`" and rotates
them onto the dominant basis. With `find_contours` output, ~50 % of edges
are at 45° — equidistant from both basis vectors, outside *any* snap cone
no matter how wide. Even at `snap_deg=15°` the algorithm leaves the count
unchanged. Snap is the right tool for polygons polygonized from RANSAC
wall planes (already near-axis); it is the wrong tool here.

### 2.3 Vertex-budget simplifiers (Visvalingam-Whyatt)

Drop the smallest-triangle-area vertex until N remain. Works, but you must
choose N a priori and it doesn't enforce orthogonality — five vertices
spread across one wall will outrank a single corner vertex if the corner
sits on a short edge.

### 2.4 Full Wang-Sohn / Sester building-footprint regularization

Solves a constrained least-squares problem: every edge gets an orthogonal
/ parallel / diagonal class, every class has hard or soft angle constraints,
the objective minimizes vertex displacement. Globally consistent and
"blueprint perfect."

But it has costs we didn't need to pay:

- ~500 LOC and a numerical solver, or a third-party dependency.
- Curve-handling requires explicit "free-angle" mode toggling per ring.
- Indoor rooms are processed *independently*, so the cross-ring global
  consistency that Wang-Sohn's optimizer buys us is not actionable.

### 2.5 Deep-learning polygonization (PolyMapper, HiSup, FFL-PolyNet)

Predict vertices from a mask with a CNN. Requires training data, model
maintenance, inference cost, and gives up determinism. Reasonable for a
long-term R&D track but not for a production batch pipeline.

---

## 3. The chosen design: lightweight RBF

The implemented algorithm is essentially a **lightweight Regularize-
Building-Footprint** built around three ideas:

1. **Global line clustering**, not consecutive-edge tracking. Edges that
   belong to one physical wall produce the same `(angle, perp_offset)` pair
   even if interrupted by staircase risers — they cluster together no
   matter where they sit in the ring.
2. **Staircase absorption as a separate pass**, after lines are known.
   A 45° riser at a horizontal wall doesn't classify by its own direction,
   but its two endpoints are both within the wall's inlier band. Absorbing
   it into the wall after the fact is the natural fix.
3. **Reconstruct corners by line-line intersection**, not by keeping
   sampled points. One mathematical operation per corner, not one vertex
   per cell of grid resolution.

The full pipeline runs per ring (outer or hole), independently per room:

```
        ┌──────────────────────────────────────┐
        │  Input: ring of N vertices (often    │
        │  100+ for find_contours output)      │
        └─────────────────┬────────────────────┘
                          │
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage A. RDP pre-pass (ε ≈ 5 cm)     │
        │ — coarse vertex dedup before the     │
        │   regularizer touches anything.      │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage B. Per-edge characterization   │
        │ — (angle mod π, perp offset to       │
        │   origin) for every edge.            │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage C. Greedy line discovery       │
        │ — pick the seed with largest         │
        │   total-inlier length; accept if     │
        │   ≥ min_line_length_m; repeat.       │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage D. Staircase absorption        │
        │ — reassign unassigned edges by       │
        │   endpoint-to-line proximity.        │
        │   Iterate to convergence.            │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage E. Line merging                │
        │ — fuse near-parallel lines whose     │
        │   anchors are within merge_band.     │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage F. Dominant-axis snap          │
        │ — rotate each line onto basis if     │
        │   within snap_deg of basis.          │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage G. Walk + reconstruct          │
        │ — group consecutive same-line edges  │
        │   into runs; emit one vertex per     │
        │   run boundary by intersection or    │
        │   projection.                        │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage H. Final RDP at ε = 2 cm       │
        │ — collapse residual near-collinear   │
        │   vertices.                          │
        └─────────────────┬────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │ Stage I. Area-drift guard            │
        │ — if |Δarea| / area_in > area_tol,   │
        │   revert to input ring unchanged.    │
        └─────────────────┬────────────────────┘
                          ▼
                 Final regularized ring
```

The result is **deterministic** (no RNG anywhere), **fall-back-safe** (any
degenerate output reverts to input), and **curve-friendly** (edges that
don't fit any line are preserved as-is).

---

## 4. Stage-by-stage deep dive

### 4.1 Stage A — RDP pre-pass

`shapely.simplify(tolerance_m, preserve_topology=True)` at ε = 5 cm.

This is **not** the workhorse — it removes the trivially redundant points
that `find_contours` emits when a contour goes perfectly straight for many
cells in a row. Its main job is to reduce the input size for everything
downstream. Tolerance is intentionally below the staircase amplitude (≈ 7
cm worst-case for grid_res = 10 cm) so that no real geometric feature is
destroyed before the regularizer sees the polygon.

Code: `_rdp_ring()` in `boundary_simplify.py:37-49`.

### 4.2 Stage B — Per-edge characterization

For each edge $e_i$ of the closed ring, compute:

- $\theta_i = \arctan2(\Delta y, \Delta x) \mod \pi$ — direction reduced
  to $[0, \pi)$ because edge orientation is line-symmetric.
- $\rho_i = m_i \cdot n_i$ — signed perpendicular offset to the origin,
  where $m_i$ is the edge midpoint and $n_i = (-\sin\theta_i, \cos\theta_i)$
  is the edge normal.
- $L_i = \lVert e_i \rVert$ — edge length.

**Why this canonicalization works.** Two edges that lie on the same infinite
line — even far apart on the ring — produce nearly identical $(\theta, \rho)$
pairs. This is the geometric kernel that lets us cluster edges *globally*
across the ring instead of via consecutive walking.

Code: `boundary_simplify.py:289-300`.

### 4.3 Stage C — Greedy line discovery

For each unassigned edge $i$, compute the inlier mask:

$$
\text{mask}(i) = \{ j : \; |\theta_j - \theta_i|_{\bmod\pi} < \tau_\theta \;\land\; |\rho_j - \rho_i| < b_\text{band} \;\land\; \text{unassigned}(j) \}
$$

with score = $\sum_{j \in \text{mask}(i)} L_j$. Pick the seed $i^\star$
with the highest score. If that score ≥ `min_line_length_m`, accept: refit
the line with PCA on the union of all inlier edges' endpoints, mark all
inliers as assigned to this line, and repeat. Otherwise stop.

**Why greedy.** We considered Hough transform (vote in $(\theta, \rho)$
space then peak-detect) and exhaustive RANSAC (sample pairs of points,
score by inliers, repeat). Greedy seed selection is equivalent to a
deterministic Hough peak detector with the bonus that each accepted peak
removes its inliers from the pool — preventing nested overlapping detections.

**Why "min_line_length_m" instead of "min_inlier_count_n"**. Total inlier
length is grid-resolution-invariant. A short wall sampled by 12 cells of
10 cm and a long wall sampled by 3 cells of 50 cm contribute the same
length; tying the threshold to count would bias toward whatever grid_res
was used upstream.

Code: `boundary_simplify.py:304-343`.

### 4.4 Stage D — Staircase absorption

After greedy discovery, ~40 % of edges are typically still unassigned. They
are mostly the 45° diagonal risers from `find_contours`. Each riser has
both endpoints within the wall's inlier band even though the riser's own
direction is 45° from the wall's direction.

For each unassigned edge $e_i = (p_a, p_b)$:

$$
\text{best\_line}(i) = \arg\min_k \max\big(d_\perp(p_a, L_k),\; d_\perp(p_b, L_k)\big)
\quad \text{subject to} \quad \max(\cdot) < 2 b_\text{band}
$$

If no line satisfies the threshold, the edge stays unassigned (it's a real
curve). Otherwise it joins `best_line(i)`. After one full sweep, refit
each line with PCA on its expanded inlier set. Iterate up to 4 times,
breaking on convergence.

**Why "worst endpoint" rather than midpoint or mean**. A staircase riser
straddles the wall: its midpoint sits ~5 cm above the wall but each
endpoint is *on* the wall. Using the worst endpoint forces both ends to be
explained by the same line, which is exactly what distinguishes a riser
(both endpoints near the wall) from a true cross-wall bridge edge
(endpoints on two different walls).

Code: `boundary_simplify.py:345-388`.

### 4.5 Stage E — Line merging

A wiggly wall — say the top edge of a room that wanders by ±10 cm because
of grid quantization — produces several near-parallel lines at slightly
different offsets after greedy discovery. After absorption these all carry
real inliers. Without merging, when the walk reaches them as consecutive
runs, each line-to-line intersection is computed between two nearly-parallel
lines and the intersection point can be hundreds of meters from the room.

Merge two lines $L_i, L_j$ when:

$$
\arccos(|d_i \cdot d_j|) < \tau_\theta \quad \text{and} \quad \max\big(d_\perp(a_i, L_j),\; d_\perp(a_j, L_i)\big) < 1.5 \cdot b_\text{band}
$$

On merge: union the inlier edge sets, PCA-refit, reassign edges, mark the
absorbed line as deleted. Repeat until no further merges happen. Finally
compact the line array and remap edge assignments to the new ids.

**Why the perpendicular distance test is *symmetric* (both directions)**:
$d_\perp(a_i, L_j)$ alone is not symmetric when the lines have slightly
different orientations. Requiring both projections forces the lines to be
truly close, not just close in one projection.

Code: `boundary_simplify.py:390-450`.

### 4.6 Stage F — Dominant-axis snap

For each surviving line, compute its angle in $[0, 90°)$ (folded to one
quadrant because walls and their perpendiculars are interchangeable for
basis detection). Build a length-weighted histogram over 90 1° bins,
smooth with a 5-tap convolution to be robust against ±1° quantization
noise, and take the peak as the dominant axis $\hat\theta$.

For each line $L_k$ with direction $d_k$:

- If $\angle(d_k, e_1) < \tau_\text{snap}$ and $e_1$ is closer than $e_2$,
  set $d_k \leftarrow \pm e_1$ (sign preserved from $d_k \cdot e_1$).
- Else if $\angle(d_k, e_2) < \tau_\text{snap}$, set $d_k \leftarrow \pm e_2$.
- Else leave unchanged.

The line's anchor is **not modified**, so its offset is preserved — only
direction is straightened. This means parallel walls stay parallel and
their separation is unchanged.

**Why fold to $[0°, 90°)$**. For Manhattan rooms, the basis is one axis
$\hat\theta$ and its perpendicular $\hat\theta + 90°$. By folding the
histogram modulo 90°, both horizontal walls and vertical walls vote
together for the same dominant axis. Without the fold, a square room
would have two equal peaks at 0° and 90° and the algorithm would have to
pick arbitrarily.

Code: `boundary_simplify.py:452-481`.

### 4.7 Stage G — Walk and reconstruct

Find a transition index $i^\star$ where `assigned[i] != assigned[i-1]` so
we don't start in the middle of a run. Walk forward grouping consecutive
edges that share `line_id` (including `line_id = -1` for unassigned curve
edges) into runs.

For each run $R_k$ → $R_{k+1}$ boundary, emit one vertex:

| `cur.line_id`  | `nxt.line_id`     | Emitted vertex                        |
|----------------|-------------------|---------------------------------------|
| line A         | line B (A ≠ B)    | $L_A \cap L_B$ (line-line intersect)  |
| line A         | line A            | project end-point onto $L_A$          |
| line A         | curve (−1)        | project end-point onto $L_A$          |
| curve (−1)     | line A            | project end-point onto $L_A$          |
| curve (−1)     | curve (−1)        | keep original endpoint                |

If a run is a **curve**, its interior points (edges 1..end) are also emitted
verbatim — the curve is preserved as point samples, not approximated by a
straight line.

**Why "project end-point onto line"** when transitioning from line→curve.
The line is the geometrically-cleaned location of the wall; the original
endpoint is somewhere within the inlier band of that line. Projection
moves the endpoint *onto* the cleaned line, so the curve attaches without
a tiny visible jag.

Code: `boundary_simplify.py:496-547`.

### 4.8 Stage H — Final RDP cleanup

`new_poly.simplify(0.02, preserve_topology=True)`.

Two adjacent runs sharing the same `line_id` (because Stage E merged them
or because we accidentally walked across one wall as two runs) produce
two emitted vertices on the *same* line. These are collinear and one is
redundant. shapely's `simplify` at ε = 2 cm cleanly removes them while
being far too small to touch any real corner.

Code: `boundary_simplify.py:565-571`.

### 4.9 Stage I — Area-drift guard

$$
\text{drift} = \frac{|A_\text{new} - A_\text{in}|}{A_\text{in}}
$$

If `drift > area_tol` (default 2 %), discard the regularized ring and
return the input unchanged. This guards against:

- **Degenerate intersections**: two near-parallel detected lines whose
  intersection lies hundreds of meters from the room.
- **Self-intersecting reconstructions**: rare on Manhattan rooms but
  possible on heavily concave shapes (e.g. the corridor in storey 2 of the
  office scan).
- **Algorithm bugs**: any future change that breaks the algorithm fails
  *closed* — the worst case is regressing to the pre-regularizer baseline,
  not silently corrupting a downstream consumer.

The guard runs **per ring** so a misbehaving hole doesn't disqualify the
outer ring and vice versa.

Code: `boundary_simplify.py:573-584`.

---

## 5. Worked example: a Manhattan room

For an axis-aligned 5 m × 6 m rectangle on a 10 cm grid:

| Stage | State                                                              |
|-------|---------------------------------------------------------------------|
| Input | 113 vertices: 18 at 0°, 20 at 90°, 27 at 45°, 27 at 135°, rest noise|
| A. RDP ε=5 cm | 113 vertices (no straight runs long enough to collapse)     |
| B. characterize | per-edge $(\theta, \rho)$ computed                        |
| C. greedy lines | 19 lines accepted (1 per real wall + several wiggle dupes) |
| D. absorption | 0 unassigned remaining (all risers absorbed)                 |
| E. merge | 4 lines remaining (one per real wall)                              |
| F. snap | all 4 snapped to (0°, 90°) basis                                    |
| G. walk | 4 runs → 4 corners by intersection                                  |
| H. RDP 2 cm | 4 vertices                                                      |
| I. guard | drift = 0.3 %, accepted                                            |

Result: a clean 4-vertex rectangle, area within 0.3 % of the grid mask.

---

## 6. Worked example: a fallback case (the storey 2 corridor)

A 9.6 m × 4.4 m bounding box containing a thin 6 m² jagged corridor
strip:

| Stage | State                                                              |
|-------|---------------------------------------------------------------------|
| C. greedy lines | 23 lines accepted (corridor walls + jogs)                  |
| D. absorption | 0 unassigned                                                 |
| E. merge | 23 lines (none merged — they're at *different* offsets)            |
| G. walk | 61 runs → 54 emitted vertices                                       |
| I. guard | drift = 30.3 % (line-line intersections between two parallel walls 50 cm apart shoot to y = ±20 m), **reverted** |

Output: input unchanged at 93 vertices. The user-visible behavior is "the
regularizer left this room alone," which is the correct fail-closed
outcome. A second algorithm class (vertex-budget Visvalingam, or full
Wang-Sohn LSQ) would be needed to regularize this room shape; the current
algorithm correctly refuses to corrupt it.

---

## 7. Parameter reference

All knobs live in `SegmentationConfig` at `segmentation/config.py:188-192`.

| Name                                       | Default | Meaning                                                 |
|--------------------------------------------|---------|---------------------------------------------------------|
| `boundary_simplify_tolerance_m`            | 0.05    | Stage A RDP ε. Set to ~½ × grid_res.                    |
| `boundary_regularize_enabled`              | `True`  | Master toggle. When False, legacy snap stage runs instead. |
| `boundary_regularize_inlier_band_m`        | 0.15    | $b_\text{band}$. Edge offset tolerance for line clustering. Roughly 1.5 × grid_res. |
| `boundary_regularize_angle_tol_deg`        | 12.0    | $\tau_\theta$. Angle tolerance for line clustering + line merging. |
| `boundary_regularize_min_line_length_m`    | 0.50    | Minimum line acceptance threshold. Below this, edges stay unassigned (treated as curve). |
| `boundary_regularize_snap_deg`             | 12.0    | $\tau_\text{snap}$. Lines within this of the dominant axis get snapped onto it. 0 disables snap. |
| `boundary_area_tolerance`                  | 0.02    | Stage I drift threshold. 2 % is safe; below 1 % rejects too many genuinely Manhattan rooms. |

### Tuning intuitions

- **Rooms look over-simplified (real features erased)**: drop
  `min_line_length_m` to 0.30 m so smaller alcoves survive.
- **Rooms look noisy / not enough reduction**: raise `inlier_band_m` to
  0.25 m so more wiggle gets merged.
- **Polygons drift in area** (rare with default guard): tighten
  `boundary_area_tolerance` to 0.01.
- **Diagonal walls flatten when they shouldn't**: drop `snap_deg` to 8°
  or 5°.
- **Curved features straighten when they shouldn't**: raise
  `min_line_length_m` — short edges should stay curve, not become line.

---

## 8. Where the code lives

```
segmentation/
├── boundary_simplify.py
│   ├── _pca_line_2d()              — 2D PCA line fit (helper)
│   ├── _perp_dist_2d()             — point-to-line distance (helper)
│   ├── _line_intersect()           — line-line intersection (helper)
│   ├── _project_point_on_line()    — projection (helper)
│   ├── _rdp_ring()                 — Stage A / Stage H wrapper
│   ├── _line_regularize_ring()     — Stages B–I, the main routine
│   ├── _snap_ring() (legacy)       — superseded by Stage F; kept for
│   │                                  non-regularizer code paths
│   ├── _dominant_axis_angle()      — used by legacy snap
│   └── simplify_room_polygon()     — public entry point
├── config.py                       — SegmentationConfig dataclass
└── region_growing.py:2122-2147     — single call site
```

Tests / dev utilities (not on the production path):

- `tests/resnap_existing_rooms.py` — parameter-sweep driver. Runs four
  config variants on an existing `rooms.json` and writes a side-by-side
  PNG. Useful when tuning for a new scan.
- `tests/render_room_map_from_json.py` — emits a 2-panel `_room_map.png`
  directly from `rooms.json` (no raster needed). Useful for visualizing
  what a stored JSON looks like.

---

## 9. Results on the office scan

| Metric                       | Before regularizer | After regularizer | Δ        |
|------------------------------|--------------------|--------------------|----------|
| Total vertices               | 430                | 156                | −64 %    |
| `rooms.json` size            | 36.8 kB            | 17.6 kB            | −52 %    |
| Storey 1 room 1 vertices     | 113                | 4                  | −96 %    |
| Storey 1 room 4 vertices     | 33                 | 5                  | −85 %    |
| Storey 2 corridor (fallback) | 93                 | 93                 | 0 % (correct) |
| Max area drift               | —                  | 1.55 %             | under 2 % guard |

The visual outcome on the storey 1 layout is indistinguishable from a
hand-drawn blueprint, with each Manhattan room rendered as a 4–7-vertex
polygon and the corridor in storey 2 preserved at its full point density.

---

## 10. Future work

These are out of scope for the current implementation but worth knowing
for the next iteration:

- **A second-tier algorithm for the fallback cases**. The storey 2
  corridor is genuinely non-Manhattan and the current algorithm correctly
  declines. A Visvalingam-Whyatt or constrained-LSQ pass could handle it.
- **Per-scan parameter auto-tune**. `inlier_band_m` is currently chosen by
  hand to be ~1.5 × the typical `grid_res`. It could be derived from the
  upstream `grid_info` passed into Stage 4.
- **Curve segment fitting**. Curved walls are currently kept as point
  samples. A circular-arc fit on long unassigned spans would let us emit
  centre + radius + angular extent instead of dozens of points.
- **Cross-room consistency**. Each room is regularized independently. Two
  rooms sharing a wall could detect that wall jointly and snap to the
  same line — relevant when the platform consumes adjacent-room
  topology.

If any of those become product blockers, the place to start is
`_line_regularize_ring()` — its 6 stages are factored loosely enough that
new ones can slot in without disturbing the guard contract.
