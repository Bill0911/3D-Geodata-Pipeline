from dataclasses import dataclass


@dataclass
class SegmentationConfig:
    """All tunable parameters for the region growing room segmentation."""

    # ── Room filtering ──
    min_room_area_m2: float = 0.5
    min_room_width_m: float = 0.5    # discard thin-strip Voronoi artifacts

    # ── Wall barrier morphology ──
    wall_closing_iters: int = 2
    wall_erosion_iters: int = 1

    # ── Region labeling connectivity ──
    connectivity: int = 4

    # ── Structural envelope ──
    envelope_closing_iters: int = 5

    # ── Floor seed ──
    floor_seed_dilation: int = 3

    # ── Ceiling-gap detection ──
    ceiling_gap_enabled: bool = False
    ceiling_dilation: int = 3
    exclude_outdoor: bool = True

    # ── Floating wall fragment removal (pre-flood-fill) ──
    # A wall barrier component is removed if ALL of these are true:
    #  • SHORT: bounding-box max dimension < wall_min_real_length_m
    #  • ISOLATED: no other wall within wall_min_connection_radius_m
    # Real walls are typically either long (room walls are metres long) or
    # connected to other walls at corners/junctions.  Ghost walls from furniture
    # or RANSAC noise are short, isolated stubs floating inside a room.
    wall_floating_removal_enabled: bool = True
    wall_min_real_length_m: float = 1.5         # <1.5 m AND isolated → artifact
    wall_min_connection_radius_m: float = 0.3   # other wall closer than this → kept

    # ── Doorway gap sealing (pre-flood-fill) ──
    doorway_seal_enabled: bool = True
    doorway_seal_min_m: float = 0.5
    doorway_seal_max_m: float = 1.4
    doorway_seal_cos_thresh: float = 0.95
    doorway_seal_min_room_depth_m: float = 1.0
    doorway_seal_max_room_depth_m: float = 7.0

    # ── Bottleneck detection ── DISABLED
    bottleneck_enabled: bool = False
    bottleneck_min_width_m: float = 0.5
    bottleneck_max_width_m: float = 2.0
    bottleneck_wall_search_m: float = 0.3
    bottleneck_max_aspect_ratio: float = 6.0

    # ── Floor coverage constraint ──
    floor_coverage_max_dist_m: float = 0.5

    # ── REST wall augmentation ──
    rest_wall_min_height_coverage: float = 0.8

    # ── Oversized room splitting ── VORONOI DISABLED: unreliable across scan types
    voronoi_enabled: bool = False
    oversized_room_m2: float = 50.0
    voronoi_max_erosion: int = 15

    # ── Wall barrier mode ──
    wall_barrier_mode: str = "morphological"

    # ── RANSAC line barrier parameters ──
    wall_reassign_max_dist_factor: float = 2.0
    wall_line_ransac_residual_m: float = 0.03
    wall_line_min_points: int = 20
    wall_line_min_length_m: float = 0.3
    wall_gap_close_max_m: float = 0.5
    wall_gap_doorway_min_m: float = 0.5
    wall_gap_doorway_max_m: float = 2.0

    # ── Room splitting mode: WATERSHED ──
    room_split_mode: str = "watershed"

    # ── Watershed parameters ──
    # peak_min_depth: minimum distance-transform value (m) for a cell to seed
    #   a watershed marker.  Drives the SMALLEST detectable room: a room must
    #   be at least 2 × this wide for its centre to qualify as a peak.  0.4 m
    #   → catches rooms ≥ 0.8 m wide (essentially everything realistic).
    # saddle_max: max distance-transform at boundary BETWEEN two regions before
    #   they get merged.  0.7 m keeps rooms separate through passages up to
    #   1.4 m wide (residential-doorway upper bound); deeper saddles indicate
    #   open hallways/archways and force a merge.  saddle_ratio = 0.55
    #   prevents merging small rooms whose doorway saddle is proportionally
    #   deep.  These are independent of peak_min_depth: peak controls how many
    #   seeds we get; saddle controls which seeds get merged back together.
    watershed_peak_min_depth_m: float = 0.4
    watershed_saddle_max_m: float = 0.7
    watershed_saddle_ratio: float = 0.55
    watershed_min_marker_dist_m: float = 0.8
    watershed_min_room_area_m2: float = 1.5

    # ── 3D saddle wall-density check (next implementation phase) ──
    # When enabled, each watershed saddle location is validated by querying
    # wall_points_3d within a cylinder of radius saddle_wall_radius_m and
    # height [floor+0.3m, floor+2.5m].  If density > saddle_wall_min_density,
    # the saddle is a doorway (split); otherwise it is open space (merge).
    # This eliminates the saddle threshold ambiguity between doorways and L-bends.
    saddle_wall_check_enabled: bool = True    # veto watershed merges at RANSAC-gap doorways
    # The check converts the deepest saddle cell to a 3D world position and
    # computes its distance to every RANSAC wall plane.  If distance < 2×
    # ransac_threshold the saddle is ON a wall plane (the wall was detected
    # but the 2D barrier has a gap) → the merge is a doorway, veto it.
    # Genuine corridors/L-bends have their saddle in free air → distance is
    # large → merge is allowed.
    saddle_wall_height_min_m: float = 0.3   # lower bound of vertical sampling band (m above floor)
    saddle_wall_height_max_m: float = 2.5   # upper bound of vertical sampling band

    # ── No-wall-evidence merge (inverse of saddle wall-plane veto) ──
    # Watershed creates region boundaries even where no real wall exists
    # (the equidistant line between two distance-transform peaks).  When the
    # MINIMUM distance from any boundary cell to any RANSAC wall plane is
    # greater than (no_wall_merge_factor × ransac_threshold), there is no
    # wall anywhere along the boundary → the two regions are physically the
    # same room, force-merge them.  3.0 × threshold ≈ 0.12 m is generous
    # enough that even a partially-detected wall keeps regions separate, but
    # tight enough that fictional diagonal cuts through open space collapse.
    watershed_no_wall_merge_factor: float = 3.0

    # ── Strict wall-mask policy ──
    # When True, a watershed boundary is KEPT only if a sufficient fraction of
    # its cells run *along* the rasterized wall mask (i.e. close to actual
    # detected wall cells in 2D), not just close to the infinite extension of
    # any RANSAC plane equation.  Eliminates "fictional" splits that slice a
    # single room in two because watershed found two distance-transform peaks
    # inside it.
    # Trade-off: any doorway whose wall was missed by RANSAC AND not caught by
    # _seal_doorway_gaps will now collapse the two rooms into one.  Disable to
    # restore the legacy saddle-width-driven decision.
    watershed_require_wall_plane_for_split: bool = True
    # A boundary cell counts as "on wall" if its 2D distance to the nearest
    # wall_barrier cell is ≤ this value (metres).  Default 0.4 m comfortably
    # covers a typical 0.8 m doorway (centre of door is 0.4 m from each jamb).
    watershed_strict_wall_dist_m: float = 0.4
    # Minimum fraction of boundary cells that must satisfy the above for the
    # boundary to be kept.  Doorway boundaries are short and run between two
    # close jambs → ~all cells qualify.  Fictional cuts across an open room
    # have only their endpoints near walls → fraction is small → boundary is
    # discarded.
    watershed_strict_min_fraction: float = 0.5
    # ── Strict-mode wall-direction test (informational + force-merge) ──
    # At each boundary endpoint, walk this many metres OUTWARD along the
    # boundary's principal axis and count wall_barrier cells in the window.
    # A doorway's surrounding wall runs PARALLEL to the boundary direction
    # and extends along it for many cells → fraction ≈ 100%.  A corridor
    # cut's walls run PERPENDICULAR to the boundary direction and only
    # intersect the ahead window for their THICKNESS (~3 cells after
    # morphological closing) → fraction stays well below 100%.
    # 0.50 m ≈ 7 cells at grid_res=0.07 m, well past rasterised wall
    # thickness while short enough that nearby adjacent-room walls don't
    # accidentally land in the window.
    watershed_wall_ahead_m: float = 0.50

    # ── Force-merge thresholds (combined-evidence gate) ──
    # The wall-direction test alone is too aggressive on missed-doorway
    # rooms (it merges them into the hallway when their RANSAC walls were
    # not detected).  A boundary is force-merged ONLY when BOTH:
    #     saddle_depth > watershed_force_merge_saddle_m  (wide passage)
    #   AND
    #     dir_frac     < watershed_force_merge_dir_max   (no wall along
    #                                                     boundary axis)
    # Tight constrictions (small saddle) are protected as likely real
    # doorways even when their surrounding walls were missed upstream.
    watershed_force_merge_saddle_m: float = 0.30
    watershed_force_merge_dir_max: float = 0.50

    # ── Boundary simplification (output-side; affects rooms.json only) ──
    # Reduces per-room polygon vertex counts before serialization. Two
    # independent dials: RDP tolerance shrinks the polygon; Manhattan snap
    # straightens near-orthogonal walls onto a data-driven dominant axis.
    # area_tolerance acts as a safety guard: any ring whose simplified-vs-
    # original area drifts beyond this fraction falls back to the unsimplified
    # ring (logged), so noisy non-Manhattan rooms never silently corrupt.
    # boundary_emit_2d=True drops the redundant per-vertex z (constant per
    # room = floor_z) and emits boundary_2d / holes_2d instead.
    boundary_simplify_tolerance_m: float = 0.05   # 0.0 disables RDP
    boundary_orthogonal_snap_deg: float = 8.0     # 0.0 disables snap
    # Hybrid line-regularization (greedy line-RANSAC + axis snap +
    # corner-intersection). When ``boundary_regularize_enabled`` is True it
    # takes precedence over the legacy snap stage. Designed for
    # ``find_contours``-sourced room polygons where ~50% of edges are 45°
    # staircase artifacts that legacy snap cannot collapse.
    boundary_regularize_enabled: bool = True
    boundary_regularize_inlier_band_m: float = 0.15        # ≈ 1.5x grid_res
    boundary_regularize_angle_tol_deg: float = 12.0        # angle bin tolerance
    boundary_regularize_min_line_length_m: float = 0.50    # below = curve span
    boundary_regularize_snap_deg: float = 12.0             # 0.0 disables axis snap
    boundary_area_tolerance: float = 0.02         # max allowed area drift per ring
    boundary_emit_2d: bool = True                 # drop redundant z, emit *_2d
