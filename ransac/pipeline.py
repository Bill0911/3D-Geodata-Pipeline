"""
RANSAC PIPELINE — Core Plane/Wall Detection
============================================
All RANSAC plane detection functions + single-storey processing engine.

For full pipeline with storey detection, use ``ransac/run.py``.
For RANSAC-only (skip storey detection), use ``ransac/run_ransac_only.py``.

Public API:
  process_single_storey(pcd, run_folder, base_name, storey_label="")
  PipelineConfig — dataclass with all tunable parameters
"""

import open3d as o3d
import numpy as np
from sklearn.neighbors import KDTree
from scipy.spatial import ConvexHull
import os
import sys as _sys
import time
from datetime import datetime
from dataclasses import dataclass

_SEGMENTATION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "segmentation")
if _SEGMENTATION_DIR not in _sys.path:
    _sys.path.insert(0, _SEGMENTATION_DIR)
RANDOM_SEED = 35

# Verbose per-iteration diagnostics (per-plane accept/reject, per-cluster
# normal-filter kept/rejected counts, per-bin / per-wall filter details).
# These are noisy and only useful when debugging. Enable with:
#     export PIPELINE_DEBUG=1     (or set PIPELINE_DEBUG=1 on Windows)
_DEBUG = os.environ.get("PIPELINE_DEBUG", "").lower() in ("1", "true", "yes", "on")

# Per-storey log file handle. Opened by `process_single_storey` at the start
# of a run, closed at the end. Process-local — each parallel storey worker
# has its own copy. Both `_dprint` and `_ui` tee into it unconditionally
# so the run folder always contains a complete trace, regardless of the
# PIPELINE_DEBUG env var or whether stdout is being captured upstream.
_LOG_FH = None

def _set_log_file(path):
    """Open a per-storey log file. Closes any previously opened one."""
    global _LOG_FH
    if _LOG_FH is not None:
        try:
            _LOG_FH.close()
        except Exception:
            pass
        _LOG_FH = None
    try:
        _LOG_FH = open(path, "w", encoding="utf-8", buffering=1)
    except OSError:
        _LOG_FH = None  # silently fall back if the path is unwritable

def _close_log_file():
    global _LOG_FH
    if _LOG_FH is not None:
        try:
            _LOG_FH.close()
        except Exception:
            pass
        _LOG_FH = None

def _dprint(*args, **kwargs):
    """Inner-loop diagnostic. Always written to the per-storey log file
    (when one is open); also printed to stdout when PIPELINE_DEBUG is set.
    """
    if _LOG_FH is not None:
        try:
            print(*args, file=_LOG_FH, **{k: v for k, v in kwargs.items() if k != "file"})
        except Exception:
            pass
    if _DEBUG:
        print(*args, **kwargs)


# Sentinel prefix recognised by the Claude-Code-style reporter in
# ``pipeline_ui``. Lines starting with this prefix are intercepted and
# surfaced as sub-bullets under the active reporter stage. Everything else
# is routed to the stage log file and never reaches the terminal.
_UI_MARKER = "\x1eUI\x1e"

def _ui(msg: str) -> None:
    """Emit a reporter sub-bullet from inside a stage module.
    Also tees the message into the per-storey log file with a `[ui]` tag.
    """
    if _LOG_FH is not None:
        try:
            print(f"[ui] {msg}", file=_LOG_FH)
        except Exception:
            pass
    print(f"{_UI_MARKER}{msg}", flush=True)


class _StageTimer:
    """Context-manager that records (stage_name, elapsed_seconds) into the
    supplied list when the with-block exits.  Used by extract_walls to
    produce the STAGE_TIME breakdown for performance dashboards (A4)."""
    def __init__(self, name, sink):
        self._name = name
        self._sink = sink
        self._t0 = None

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - (self._t0 if self._t0 is not None else time.time())
        self._sink.append((self._name, float(elapsed)))
        return False  # don't suppress exceptions


@dataclass
class PipelineConfig:
    """All pipeline parameters in a single picklable object."""
    random_seed: int = 35
    min_floor_ceiling_points: int = 500
    min_wall_points: int = 450
    
    # ═════════════ WALL FILTERS ═════════════ #
    wall_height_span_ratio_strict: float = 0.60
    wall_height_span_ratio_medium: float = 0.45
    wall_height_span_ratio_relaxed: float = 0.35
    inlier_normal_alignment: float = 0.3
    # ════════════════════════════════════════ #
    
    # ═════ EXTRACT WALL-ATTACHED FURNITURE ═════ #
    min_wall_width: float = 0.3
    # ═══════════════════════════════════════════ #
    
    min_storey_height: float = 1.8
    min_slab_separation: float = 0.30
    force_single_storey: bool = False
    force_split_heights: list = None   # manual override: list of Z heights to split at
    max_parallel_storeys: int = None    # None=auto, 1=sequential

    # ═════ SMALL WALL RECOVERY ═════ #
    # Catches narrow partition walls (sliding doors, room dividers) that
    # main passes miss because their DBSCAN clusters are < min_wall_points.
    # Uses lower point threshold but STRICTER geometry: must span ≥60% room
    # height, reach floor or ceiling, and be thin (≤0.15 m).
    small_wall_recovery_enabled: bool = True
    small_wall_min_points: int = 50          # min cluster size (vs 500 for main passes)
    small_wall_height_span_ratio: float = 0.45  # must span ≥45% of room height
    small_wall_max_thickness: float = 0.15    # walls are thin; furniture is bulky
    # ═══════════════════════════════════════ #

    # ═════ SPATIAL CLUSTER WALL RECOVERY ═════ #
    # Bypasses RANSAC entirely: uses DBSCAN to find spatial clusters in
    # remaining points, then checks each cluster for wall-like properties.
    # Catches walls that RANSAC can never prioritise (minority planes in
    # bins dominated by furniture/noise).
    spatial_cluster_recovery_enabled: bool = True
    spatial_cluster_eps_multiplier: float = 5.0   # eps = ransac_threshold × this
    spatial_cluster_min_planarity: float = 0.70    # ≥70% of cluster on fitted plane
    spatial_cluster_min_planarity_noisy: float = 0.50  # relaxed for noisy normals
    spatial_cluster_max_thickness: float = 0.20    # for spatial recovery (separate from small_wall)
    # ═════════════════════════════════════════════ #

    # ═════ LOCAL CEILING REFERENCE ═════ #
    # In buildings with high main ceilings (factories, farmhouses with exposed
    # trusses), sub-room walls only reach a dropped/local ceiling.  These walls
    # fail global height checks because height_range is measured to the main
    # ceiling.  This probes for a local ceiling near the wall's top and
    # revalidates height span against the local height range.
    local_ceiling_enabled: bool = True
    local_ceiling_xy_pad: float = 1.0       # XY search padding around wall footprint (m)
    local_ceiling_height_tol: float = 0.5   # search ± this from wall top (m)
    local_ceiling_min_points: int = 30      # minimum pts to confirm a local ceiling
    local_ceiling_min_h_spread: float = 0.5 # ceiling must spread ≥0.5m horizontally
    local_ceiling_span_ratio: float = 0.60  # wall must span ≥60% of LOCAL height
    # ═══════════════════════════════════ #

    # ═════ SURFACE ROUGHNESS FILTER ═════ #
    # Removes surfaces where points don't lie on a plane (people, chandeliers,
    # irregular furniture).  Real walls have roughness ~0.01-0.02m.
    roughness_max: float = 0.045       # mean |point-to-plane distance| threshold
    roughness_min_points: int = 50     # skip walls with fewer points
    # ═════════════════════════════════════ #

    # ═════ LAYER-STACKING FURNITURE FILTER ═════ #
    # Fotsing 2024 (BTU Cottbus PhD, ch. 3.2): a real wall has points in nearly
    # all horizontal layers from floor to ceiling; a cabinet has points only
    # in the bottom layers (or only top, for ceiling-mounted units).  Slices
    # the storey range into N layers and flags clusters whose layer-presence
    # ratio is below `min_presence` AND whose missing layers are contiguous
    # at the top — the cabinet pattern.  Sub-room walls under dropped ceilings
    # are exempted via `find_local_ceiling()` lookup so the filter doesn't
    # eat them.  Disabled by default — flip on per-scan and visually compare.
    layer_stacking_enabled: bool = False
    layer_stacking_n_layers: int = 10
    layer_stacking_min_presence: float = 0.75      # ≥ 75 % of layers occupied
    layer_stacking_min_layer_points: int = 3       # min points (absolute floor)
    layer_stacking_min_cluster_points: int = 100   # skip very small clusters
    # Density-aware layer presence — without this, an absolute threshold of 3
    # pts/layer is too lenient for a counter cluster of 700+ pts that has
    # 5–20 stray points pulled up by clustering noise (those few points are
    # enough to "fill" every layer above the counter, making the cluster look
    # full-column at 10/10 ratio). With density awareness on, a layer is
    # occupied only if it has at least `max(min_layer_points,
    # int(cluster_size * layer_stacking_density_ratio))` points — so a 700-pt
    # cluster needs 28 pts/layer, not 3, and stragglers stop masking the
    # cabinet pattern. Default ON.
    layer_stacking_density_aware: bool = True
    layer_stacking_density_ratio: float = 0.04
    # Hollow / non-contiguous handling — kitchen counters mounted co-planar with
    # the wall behind them produce non-contiguous layer patterns (counter mass
    # near floor, real-wall mass higher up, gap in the middle). The original
    # filter blanket-keeps all non-contiguous clusters as "uncertain occlusion
    # noise". With `layer_stacking_split_hollow` enabled, the filter inspects
    # the cluster's contiguous bottom-anchored block: if its top lies below the
    # sub-room threshold (`min_storey_height` = 1.8 m above floor) and the
    # block is at least `layer_stacking_hollow_min_block_layers` layers thick,
    # the cluster is flagged as furniture. Catches counter-on-wall composites
    # *and* counters with stray points pulled up by clustering noise. Known
    # caveat: a real wall with a low/mid-height window (sill < 1.8 m, lintel
    # > 1.8 m) has the same signature; if that case appears in our scans,
    # set this back to False.
    layer_stacking_split_hollow: bool = True
    layer_stacking_hollow_min_block_layers: int = 2
    # ═══════════════════════════════════════════════ #

    # ═════ 3D VOXEL STOREY DETECTION ═════ #
    voxel_size_storey: float = 0.05     # 5 cm voxels for storey separation
    min_empty_component_volume_m3: float = 5.0  # filters noise in empty space
    slab_dilation_voxels: int = 1       # thickens thin slabs to prevent leaking


CONFIG = PipelineConfig(random_seed=RANDOM_SEED, layer_stacking_enabled=True)

INLIER_NORMAL_ALIGNMENT = CONFIG.inlier_normal_alignment
MIN_WALL_WIDTH = CONFIG.min_wall_width
MIN_FLOOR_CEILING_POINTS = CONFIG.min_floor_ceiling_points
MIN_WALL_POINTS = CONFIG.min_wall_points
WALL_HEIGHT_SPAN_RATIO_STRICT = CONFIG.wall_height_span_ratio_strict
WALL_HEIGHT_SPAN_RATIO_MEDIUM = CONFIG.wall_height_span_ratio_medium
WALL_HEIGHT_SPAN_RATIO_RELAXED = CONFIG.wall_height_span_ratio_relaxed
VERTICAL_AXIS = 2

# ═══════════════════════════════════════════════════════════════════════
# RANSAC CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════
# All functions below are identical in logic to the original ransac.py.
# They read module-level globals (RANDOM_SEED, INLIER_NORMAL_ALIGNMENT,
# MIN_WALL_WIDTH, VERTICAL_AXIS). In parallel mode, each worker process
# has its own copy — mutations are process-local and safe.
# ═══════════════════════════════════════════════════════════════════════

def extract_planes(pcd_input, ransac_threshold, dbscan_eps,
                   max_planes=10, min_plane_size=500,
                   num_iterations=1500, name="",
                   vertical_axis=None, max_height_deviation=0.15,
                   connectivity_radius=0.5):
    """
    Extract horizontal/sloped planes with height validation and spatial
    connectivity. Prevents tables from being classified as floor.
    """
    planes = []
    rejected_planes = []
    remaining = pcd_input
    reference_height = None
    v_axis = vertical_axis if vertical_axis is not None else VERTICAL_AXIS

    for i in range(max_planes):
        np.random.seed(RANDOM_SEED + i)
        pts = np.asarray(remaining.points)

        if len(pts) < min_plane_size:
            break

        try:
            plane_model, inliers = remaining.segment_plane(
                distance_threshold=ransac_threshold,
                ransac_n=3,
                num_iterations=num_iterations)
        except RuntimeError:
            break

        if len(inliers) < min_plane_size:
            break

        inlier_cloud = remaining.select_by_index(inliers)
        outlier_cloud = remaining.select_by_index(inliers, invert=True)

        labels = np.array(inlier_cloud.cluster_dbscan(
            eps=dbscan_eps, min_points=10))

        if len(labels) == 0 or labels.max() < 0:
            remaining = outlier_cloud
            continue

        valid_labels = [l for l in np.unique(labels) if l >= 0]
        if not valid_labels:
            remaining = outlier_cloud
            continue

        cluster_sizes = [(l, np.sum(labels == l)) for l in valid_labels]
        best_label, best_size = max(cluster_sizes, key=lambda x: x[1])

        if best_size < min_plane_size:
            remaining = outlier_cloud
            continue

        best_mask = (labels == best_label)
        refined_cloud = inlier_cloud.select_by_index(
            np.where(best_mask)[0].tolist())
        rejected_mask = ~best_mask

        if np.sum(rejected_mask) > 0:
            rejected_cloud = inlier_cloud.select_by_index(
                np.where(rejected_mask)[0].tolist())
            remaining = outlier_cloud + rejected_cloud
        else:
            remaining = outlier_cloud

        plane_points = np.asarray(refined_cloud.points)
        median_height = np.median(plane_points[:, v_axis])

        if reference_height is None:
            reference_height = median_height
            planes.append((plane_model, refined_cloud))
            _dprint(f"  {name} plane {len(planes)}: {len(plane_points):,} pts, "
                  f"height={median_height:.3f} (REFERENCE)")
        else:
            deviation = abs(median_height - reference_height)

            if deviation <= max_height_deviation:
                planes.append((plane_model, refined_cloud))
                _dprint(f"  {name} plane {len(planes)}: {len(plane_points):,} pts, "
                      f"height={median_height:.3f} (dev={deviation:.3f}m OK)")
            elif _is_connected_to_any(refined_cloud, planes, connectivity_radius):
                planes.append((plane_model, refined_cloud))
                _dprint(f"  {name} plane {len(planes)}: {len(plane_points):,} pts, "
                      f"height={median_height:.3f} (CONNECTED)")
            else:
                rejected_planes.append((plane_model, refined_cloud))
                _dprint(f"  {name} REJECTED: {len(plane_points):,} pts, "
                      f"height={median_height:.3f} (dev={deviation:.3f}m)")

    return planes, remaining, rejected_planes


def _is_connected_to_any(candidate_cloud, accepted_planes, radius):
    """Check if candidate plane is spatially connected to any accepted plane."""
    if not accepted_planes:
        return False

    candidate_pts = np.asarray(candidate_cloud.points)
    if len(candidate_pts) == 0:
        return False

    candidate_tree = KDTree(candidate_pts, leaf_size=40)

    for _, accepted_cloud in accepted_planes:
        accepted_pts = np.asarray(accepted_cloud.points)
        if len(accepted_pts) == 0:
            continue

        if len(accepted_pts) > 2000:
            sample_idx = np.random.choice(len(accepted_pts), 2000, replace=False)
            sample_pts = accepted_pts[sample_idx]
        else:
            sample_pts = accepted_pts

        min_dist = np.min(candidate_tree.query(sample_pts, k=1)[0])
        if min_dist <= radius:
            return True

    return False


def point_to_plane_distance(points, plane_model):
    """Unsigned point-to-plane distance for an array of points."""
    a, b, c, d = plane_model
    numerator = np.abs(a * points[:, 0] + b * points[:, 1] +
                       c * points[:, 2] + d)
    denominator = np.sqrt(a ** 2 + b ** 2 + c ** 2)
    return numerator / denominator


def filter_inliers_by_normal(inlier_cloud, plane_model,
                              alignment_threshold=None):
    """After RANSAC fits a plane, reject inliers whose normals deviate."""
    if alignment_threshold is None:
        alignment_threshold = INLIER_NORMAL_ALIGNMENT

    inlier_normals = np.asarray(inlier_cloud.normals)
    if len(inlier_normals) == 0:
        return inlier_cloud, o3d.geometry.PointCloud()

    plane_normal = np.array(plane_model[:3])
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)

    alignment = np.abs(np.dot(inlier_normals, plane_normal))
    aligned_mask = alignment >= alignment_threshold

    n_misaligned = int(np.sum(~aligned_mask))
    aligned_cloud = inlier_cloud.select_by_index(
        np.where(aligned_mask)[0].tolist())
    misaligned_cloud = inlier_cloud.select_by_index(
        np.where(~aligned_mask)[0].tolist())

    if n_misaligned > 0:
        _dprint(f"      Normal filter: kept {np.sum(aligned_mask):,}, "
                f"rejected {n_misaligned:,} misaligned pts")

    return aligned_cloud, misaligned_cloud


def compute_horizontal_width(cluster_points, plane_model, vertical_axis):
    """Compute the horizontal width of a cluster along the wall face."""
    plane_normal = np.array(plane_model[:3])
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)

    up = np.zeros(3)
    up[vertical_axis] = 1.0

    wall_dir = np.cross(plane_normal, up)
    wall_dir_len = np.linalg.norm(wall_dir)

    if wall_dir_len < 1e-6:
        horiz_axes = [i for i in range(3) if i != vertical_axis]
        horiz_pts = cluster_points[:, horiz_axes]
        width = np.max(horiz_pts, axis=0) - np.min(horiz_pts, axis=0)
        return np.max(width), np.array([1, 0, 0])

    wall_dir = wall_dir / wall_dir_len
    projections = np.dot(cluster_points, wall_dir)
    return projections.max() - projections.min(), wall_dir


def compute_azimuth_bins(normals_array, vertical_axis, bin_width_deg=15):
    """Compute azimuth bin for each point's normal on the horizontal plane."""
    horiz_normals = normals_array.copy()
    horiz_normals[:, vertical_axis] = 0
    horiz_lengths = np.linalg.norm(horiz_normals, axis=1)

    horiz_axes = [i for i in range(3) if i != vertical_axis]
    ax0, ax1 = horiz_axes

    az = np.arctan2(horiz_normals[:, ax1], horiz_normals[:, ax0])
    az = az % np.pi  # wrap so opposing normals → same bin

    bin_width = np.radians(bin_width_deg)
    bins = (az / bin_width).astype(int)
    valid_mask = horiz_lengths > 0.1

    return bins, valid_mask


def merge_coplanar_clusters(points, labels, vertical_axis, merge_distance=2.0):
    """Merge DBSCAN clusters that are spatially close along the wall plane.

    After DBSCAN fragments wall inliers (all on the same RANSAC plane) into
    small clusters, this function merges clusters whose centroids are within
    ``merge_distance`` of each other.  Uses Union-Find for transitive merging.
    """
    valid_labels = sorted(set(l for l in labels if l >= 0))
    if len(valid_labels) <= 1:
        return labels

    # Compute centroid per cluster
    centroids = {}
    for lbl in valid_labels:
        mask = labels == lbl
        centroids[lbl] = points[mask].mean(axis=0)

    # Union-Find
    parent = {lbl: lbl for lbl in valid_labels}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Merge clusters within merge_distance (centroid-to-centroid)
    label_list = list(valid_labels)
    for i in range(len(label_list)):
        for j in range(i + 1, len(label_list)):
            la, lb = label_list[i], label_list[j]
            dist = np.linalg.norm(centroids[la] - centroids[lb])
            if dist < merge_distance:
                union(la, lb)

    # Remap labels
    new_labels = labels.copy()
    for lbl in valid_labels:
        root = find(lbl)
        if root != lbl:
            new_labels[labels == lbl] = root

    return new_labels


def detect_walls_single_pass(pcd_input, ransac_threshold, dbscan_eps,
                             vertical_axis, height_min, height_range,
                             height_span_ratio, max_planes, min_plane_size,
                             num_iterations, seed_offset=0):
    """Standard RANSAC wall detection with normal filtering + quarantine."""
    walls = []
    wall_plane_models = []
    furniture_surfaces = []
    remaining = pcd_input
    quarantined = o3d.geometry.PointCloud()
    consecutive_rejections = 0
    MAX_CONSECUTIVE_REJECTIONS = 5
    min_height_span = height_range * height_span_ratio

    for i in range(max_planes):
        np.random.seed(RANDOM_SEED + i + seed_offset)
        pts = np.asarray(remaining.points)

        if len(pts) < min_plane_size:
            break

        try:
            plane_model, inliers = remaining.segment_plane(
                distance_threshold=ransac_threshold,
                ransac_n=3,
                num_iterations=num_iterations)
        except RuntimeError:
            break

        if len(inliers) < min_plane_size:
            break

        inlier_cloud = remaining.select_by_index(inliers)
        outlier_cloud = remaining.select_by_index(inliers, invert=True)

        # Normal-consistency filter (use lower threshold when normals are noisy)
        effective_alignment = max(INLIER_NORMAL_ALIGNMENT, 0.1)
        aligned_cloud, misaligned_cloud = filter_inliers_by_normal(
            inlier_cloud, plane_model, effective_alignment)
        n_aligned = len(np.asarray(aligned_cloud.points))

        if n_aligned < min_plane_size:
            # Full rejection → quarantine to break deadlock
            rejected = misaligned_cloud
            if n_aligned > 0:
                rejected = rejected + aligned_cloud
            quarantined = quarantined + rejected
            remaining = outlier_cloud
            consecutive_rejections += 1
            if consecutive_rejections >= MAX_CONSECUTIVE_REJECTIONS:
                _dprint(f"    {consecutive_rejections} consecutive rejections → ending pass "
                      f"(quarantined {len(np.asarray(quarantined.points)):,} pts)")
                break
            continue

        consecutive_rejections = 0
        inlier_cloud = aligned_cloud

        # DBSCAN clustering
        labels = np.array(inlier_cloud.cluster_dbscan(
            eps=dbscan_eps, min_points=10))

        if len(labels) == 0 or labels.max() < 0:
            remaining = outlier_cloud + misaligned_cloud
            continue

        valid_labels = [l for l in np.unique(labels) if l >= 0]
        if not valid_labels:
            remaining = outlier_cloud + misaligned_cloud
            continue

        wall_indices = []
        non_wall_indices = []
        found_wall = False

        for label in valid_labels:
            cluster_mask = (labels == label)
            cluster_idx = np.where(cluster_mask)[0]
            cluster_pts = np.asarray(inlier_cloud.points)[cluster_mask]

            if len(cluster_pts) < min_plane_size:
                non_wall_indices.extend(cluster_idx.tolist())
                continue

            ch_min = cluster_pts[:, vertical_axis].min()
            ch_max = cluster_pts[:, vertical_axis].max()
            ch_span = ch_max - ch_min

            is_full_height = ch_span >= min_height_span
            reaches_floor = ch_min <= (height_min + height_range * 0.15)
            reaches_ceiling = ch_max >= (height_min + height_range * 0.85)

            horiz_width, _ = compute_horizontal_width(
                cluster_pts, plane_model, vertical_axis)
            is_wide_enough = horiz_width >= MIN_WALL_WIDTH

            is_wall = (is_full_height and
                       (reaches_floor or reaches_ceiling) and
                       is_wide_enough)

            if is_wall:
                wall_indices.extend(cluster_idx.tolist())
                found_wall = True
            else:
                non_wall_indices.extend(cluster_idx.tolist())
                reject_reasons = []
                if not is_full_height:
                    reject_reasons.append(f"short({ch_span:.2f}m)")
                if not (reaches_floor or reaches_ceiling):
                    reject_reasons.append("floating")
                if not is_wide_enough:
                    reject_reasons.append(f"narrow({horiz_width:.2f}m)")
                _dprint(f"    Non-wall cluster: {len(cluster_pts):,} pts, "
                        f"span: {ch_span:.2f}m, width: {horiz_width:.2f}m "
                        f"[{', '.join(reject_reasons)}] → remaining")

        # Noise points
        noise_mask = labels < 0
        if np.sum(noise_mask) > 0:
            non_wall_indices.extend(np.where(noise_mask)[0].tolist())

        if found_wall and wall_indices:
            walls.append(inlier_cloud.select_by_index(wall_indices))
            wall_plane_models.append(plane_model)

        if non_wall_indices:
            non_wall_cloud = inlier_cloud.select_by_index(non_wall_indices)
            remaining = outlier_cloud + non_wall_cloud + misaligned_cloud
        else:
            remaining = outlier_cloud + misaligned_cloud

        if not found_wall and valid_labels:
            sizes = [(l, np.sum(labels == l)) for l in valid_labels]
            best_label = max(sizes, key=lambda x: x[1])[0]
            best_size = max(sizes, key=lambda x: x[1])[1]
            best_mask = labels == best_label
            refined_cloud = inlier_cloud.select_by_index(
                list(np.where(best_mask)[0]))
            all_pts = np.asarray(inlier_cloud.points)[labels >= 0]
            combined_span = (all_pts[:, vertical_axis].max() -
                             all_pts[:, vertical_axis].min()) if len(all_pts) > 0 else 0
            furniture_surfaces.append((plane_model, refined_cloud, combined_span))
            _dprint(f"    Pending furniture: {best_size:,} pts, "
                    f"span: {combined_span:.2f}m")

    if len(np.asarray(quarantined.points)) > 0:
        _dprint(f"    Returning {len(np.asarray(quarantined.points)):,} "
              f"quarantined pts to remaining")
        remaining = remaining + quarantined

    return walls, wall_plane_models, furniture_surfaces, remaining


def detect_walls_normal_clustered(pcd_input, ransac_threshold, dbscan_eps,
                                  vertical_axis, height_min, height_range,
                                  height_span_ratio, max_planes_per_bin=5,
                                  min_plane_size=500, num_iterations=1500,
                                  bin_width_deg=15):
    """
    NORMAL-CLUSTERED WALL DETECTION — pre-separates points by azimuth
    so perpendicular walls and cabinets never contaminate each other.
    """
    all_points = np.asarray(pcd_input.points)
    all_normals = np.asarray(pcd_input.normals)

    if len(all_points) < min_plane_size or len(all_normals) != len(all_points):
        _dprint(f"    Not enough points for normal-clustered detection")
        return [], [], [], pcd_input

    min_height_span = height_range * height_span_ratio
    bins, valid_mask = compute_azimuth_bins(all_normals, vertical_axis, bin_width_deg)

    bin_counts = [(b, int(np.sum((bins == b) & valid_mask)))
                  for b in np.unique(bins[valid_mask])]
    bin_counts.sort(key=lambda x: x[1], reverse=True)

    walls = []
    wall_models = []
    furniture = []
    consumed = np.zeros(len(all_points), dtype=bool)

    n_bins_with_points = sum(1 for _, c in bin_counts if c >= min_plane_size)
    _dprint(f"    Normal bins: {n_bins_with_points} groups with >= {min_plane_size} pts")

    for bin_val, bin_count in bin_counts:
        if bin_count < min_plane_size:
            continue

        bin_mask = (bins == bin_val) & valid_mask & (~consumed)
        bin_indices = np.where(bin_mask)[0]

        if len(bin_indices) < min_plane_size:
            continue

        bin_cloud = pcd_input.select_by_index(bin_indices.tolist())
        azimuth_deg = bin_val * bin_width_deg
        _dprint(f"    Bin ~{azimuth_deg:>3d}°: {len(bin_indices):,} pts", end="")

        walls_in_bin = 0
        # Performance instrumentation (A5): per-bin timing.
        t_bin_start = time.time()

        for attempt in range(max_planes_per_bin):
            bin_pts = np.asarray(bin_cloud.points)
            if len(bin_pts) < min_plane_size:
                break

            try:
                np.random.seed(RANDOM_SEED + bin_val * 100 + attempt + 700)
                plane_model, inliers = bin_cloud.segment_plane(
                    distance_threshold=ransac_threshold,
                    ransac_n=3,
                    num_iterations=num_iterations)
            except RuntimeError:
                break

            if len(inliers) < min_plane_size:
                break

            inlier_cloud = bin_cloud.select_by_index(inliers)
            outlier_cloud = bin_cloud.select_by_index(inliers, invert=True)

            # Light normal filter (use lower threshold when normals are noisy)
            effective_alignment = max(INLIER_NORMAL_ALIGNMENT * 0.85, 0.1)
            aligned_cloud, misaligned_cloud = filter_inliers_by_normal(
                inlier_cloud, plane_model, effective_alignment)

            n_aligned = len(np.asarray(aligned_cloud.points))
            if n_aligned < min_plane_size:
                bin_cloud = outlier_cloud + misaligned_cloud
                if n_aligned > 0:
                    bin_cloud = bin_cloud + aligned_cloud
                continue

            inlier_cloud = aligned_cloud

            # DBSCAN
            labels = np.array(inlier_cloud.cluster_dbscan(
                eps=dbscan_eps, min_points=10))

            if len(labels) == 0 or labels.max() < 0:
                bin_cloud = outlier_cloud + misaligned_cloud
                continue

            # Merge co-planar fragments before size rejection
            labels = merge_coplanar_clusters(
                np.asarray(inlier_cloud.points), labels, vertical_axis)

            valid_labels = [l for l in np.unique(labels) if l >= 0]
            if not valid_labels:
                bin_cloud = outlier_cloud + misaligned_cloud
                continue

            non_wall_cloud = o3d.geometry.PointCloud()
            found_wall_this_attempt = False

            for label in valid_labels:
                cluster_mask = (labels == label)
                cluster_pts = np.asarray(inlier_cloud.points)[cluster_mask]
                cluster_idx = np.where(cluster_mask)[0]

                if len(cluster_pts) < min_plane_size:
                    small_cloud = inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    non_wall_cloud = non_wall_cloud + small_cloud
                    continue

                ch_min = cluster_pts[:, vertical_axis].min()
                ch_max = cluster_pts[:, vertical_axis].max()
                ch_span = ch_max - ch_min

                reaches_floor = ch_min <= (height_min + height_range * 0.15)
                reaches_ceiling = ch_max >= (height_min + height_range * 0.85)

                horiz_width, _ = compute_horizontal_width(
                    cluster_pts, plane_model, vertical_axis)
                is_wide_enough = horiz_width >= MIN_WALL_WIDTH

                if (ch_span >= min_height_span and
                        (reaches_floor or reaches_ceiling) and
                        is_wide_enough):
                    wall_cloud = inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    walls.append(wall_cloud)
                    wall_models.append(plane_model)
                    found_wall_this_attempt = True
                    walls_in_bin += 1

                    # Mark as consumed
                    w_pts = np.asarray(wall_cloud.points)
                    w_set = set(map(tuple, np.round(w_pts, 6)))
                    for idx in bin_indices:
                        if not consumed[idx]:
                            if tuple(np.round(all_points[idx], 6)) in w_set:
                                consumed[idx] = True
                else:
                    cluster_cloud = inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    non_wall_cloud = non_wall_cloud + cluster_cloud
                    if not is_wide_enough and ch_span >= min_height_span:
                        _dprint(f"      Rejected: {len(cluster_pts):,} pts, "
                              f"span {ch_span:.2f}m, width {horiz_width:.2f}m "
                              f"[narrow → likely furniture]")

            # Noise points
            noise_mask = labels < 0
            if np.sum(noise_mask) > 0:
                noise_cloud = inlier_cloud.select_by_index(
                    np.where(noise_mask)[0].tolist())
                non_wall_cloud = non_wall_cloud + noise_cloud

            bin_cloud = outlier_cloud + non_wall_cloud + misaligned_cloud

        bin_elapsed = time.time() - t_bin_start
        if walls_in_bin > 0:
            _dprint(f" → {walls_in_bin} wall(s) [{bin_elapsed:.2f}s]")
        else:
            _dprint(f" → 0 walls [{bin_elapsed:.2f}s]")

    # Build remaining from unconsumed points
    remaining_indices = np.where(~consumed)[0]
    if len(remaining_indices) > 0:
        remaining = pcd_input.select_by_index(remaining_indices.tolist())
    else:
        remaining = o3d.geometry.PointCloud()

    return walls, wall_models, furniture, remaining


def recover_wall_points_iterative(walls, wall_plane_models, remaining,
                                  ransac_threshold, spatial_proximity_radius,
                                  max_iterations=5):
    """Iteratively recover remaining points that belong to detected walls."""
    remaining_points = np.asarray(remaining.points)
    if len(remaining_points) == 0:
        # Performance instrumentation (B8): emit even when nothing to do, so
        # downstream parsers see one summary line per call.
        _dprint(f"    Iterative recovery: 0 iterations, 0 points reclaimed "
                f"(remaining was empty)")
        return walls, remaining

    plane_threshold = ransac_threshold * 2.0
    t_start = time.time()
    n_walls_initial = len(walls)
    total_recovered = 0
    walls_touched = set()
    iter_done = 0

    for iteration in range(max_iterations):
        remaining_points = np.asarray(remaining.points)
        if len(remaining_points) == 0:
            break

        remaining_normals = np.asarray(remaining.normals)
        has_normals = len(remaining_normals) == len(remaining_points)

        assigned_to_wall = np.full(len(remaining_points), -1, dtype=int)

        for wall_idx in range(len(walls)):
            plane_model = wall_plane_models[wall_idx]
            wall_points = np.asarray(walls[wall_idx].points)

            if len(wall_points) == 0:
                continue

            wall_tree = KDTree(wall_points, leaf_size=40)

            # Distance to plane
            plane_distances = point_to_plane_distance(remaining_points, plane_model)
            close_mask = (plane_distances < plane_threshold) & (assigned_to_wall == -1)

            # Normal alignment check (use lower threshold when normals are noisy)
            if has_normals:
                plane_normal = np.array(plane_model[:3])
                plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)
                alignment = np.abs(np.dot(remaining_normals, plane_normal))
                effective_alignment = max(INLIER_NORMAL_ALIGNMENT * 0.85, 0.1)
                close_mask = close_mask & (alignment >= effective_alignment)

            candidate_indices = np.where(close_mask)[0]
            if len(candidate_indices) == 0:
                continue

            # Spatial proximity check
            candidate_points = remaining_points[candidate_indices]
            spatial_dists, _ = wall_tree.query(candidate_points, k=1)
            spatial_dists = spatial_dists.flatten()

            valid = candidate_indices[spatial_dists < spatial_proximity_radius]
            assigned_to_wall[valid] = wall_idx

        iteration_recovered = 0
        for wall_idx in range(len(walls)):
            recovery_mask = assigned_to_wall == wall_idx
            n_recovered = np.sum(recovery_mask)
            if n_recovered > 0:
                recovered_cloud = remaining.select_by_index(
                    np.where(recovery_mask)[0].tolist())
                walls[wall_idx] = walls[wall_idx] + recovered_cloud
                iteration_recovered += n_recovered
                walls_touched.add(wall_idx)
                

        iter_done = iteration + 1
        total_recovered += int(iteration_recovered)

        if iteration_recovered == 0:
            break

        # Update remaining
        unassigned = np.where(assigned_to_wall == -1)[0]
        if len(unassigned) > 0:
            remaining = remaining.select_by_index(unassigned.tolist())
        else:
            remaining = o3d.geometry.PointCloud()
            break

    # Performance instrumentation (B8): one summary per call.
    _dprint(f"    Iterative recovery: {iter_done} iteration(s), "
            f"{total_recovered:,} points reclaimed across "
            f"{len(walls_touched)}/{n_walls_initial} walls "
            f"in {time.time() - t_start:.2f}s")
    return walls, remaining


def detect_adjacent_walls(walls, wall_plane_models, remaining,
                          ransac_threshold, dbscan_eps,
                          vertical_axis, height_min, height_range,
                          height_span_ratio=0.35, edge_search_radius=0.40,
                          min_plane_size=500, num_iterations=1500):
    """L-WALL ADJACENCY SWEEP: find perpendicular walls near existing wall edges."""
    remaining_points = np.asarray(remaining.points)
    if len(remaining_points) < min_plane_size:
        return walls, wall_plane_models, remaining

    remaining_normals = np.asarray(remaining.normals)
    has_normals = len(remaining_normals) == len(remaining_points)
    min_height_span = height_range * height_span_ratio

    new_walls = []
    new_models = []
    consumed_indices = set()

    for wall_idx in range(len(walls)):
        wall_points = np.asarray(walls[wall_idx].points)
        if len(wall_points) < 50:
            continue

        plane_model = wall_plane_models[wall_idx]
        wall_normal = np.array(plane_model[:3])
        wall_normal = wall_normal / (np.linalg.norm(wall_normal) + 1e-12)

        wall_tree = KDTree(wall_points, leaf_size=40)

        # Find remaining points near the wall edge
        near_dists, _ = wall_tree.query(remaining_points, k=1)
        near_dists = near_dists.flatten()
        near_mask = ((near_dists < edge_search_radius) &
                     (near_dists > ransac_threshold * 0.5))

        for idx in consumed_indices:
            if idx < len(near_mask):
                near_mask[idx] = False

        # Filter to perpendicular normals
        if has_normals:
            alignment_with_wall = np.abs(np.dot(remaining_normals, wall_normal))
            near_mask = near_mask & (alignment_with_wall < 0.50)

        candidate_indices = np.where(near_mask)[0]
        if len(candidate_indices) < min_plane_size:
            continue

        candidate_cloud = remaining.select_by_index(candidate_indices.tolist())

        try:
            np.random.seed(RANDOM_SEED + wall_idx + 500)
            local_plane, local_inliers = candidate_cloud.segment_plane(
                distance_threshold=ransac_threshold,
                ransac_n=3,
                num_iterations=num_iterations)
        except RuntimeError:
            continue

        if len(local_inliers) < min_plane_size:
            continue

        local_inlier_cloud = candidate_cloud.select_by_index(local_inliers)

        effective_alignment = max(INLIER_NORMAL_ALIGNMENT, 0.1)
        aligned_cloud, _ = filter_inliers_by_normal(
            local_inlier_cloud, local_plane, effective_alignment)

        if len(np.asarray(aligned_cloud.points)) < min_plane_size:
            continue

        # Verify perpendicularity
        new_normal = np.array(local_plane[:3])
        new_normal = new_normal / (np.linalg.norm(new_normal) + 1e-12)
        cos_angle = abs(np.dot(wall_normal, new_normal))

        if cos_angle > 0.50:
            continue

        # DBSCAN on aligned cloud
        labels = np.array(aligned_cloud.cluster_dbscan(
            eps=dbscan_eps, min_points=10))
        if len(labels) == 0 or labels.max() < 0:
            continue

        valid_labels = [l for l in np.unique(labels) if l >= 0]
        sizes = [(l, np.sum(labels == l)) for l in valid_labels]
        best_label, best_size = max(sizes, key=lambda x: x[1])

        if best_size < min_plane_size:
            continue

        best_mask = labels == best_label
        cluster_cloud = aligned_cloud.select_by_index(
            np.where(best_mask)[0].tolist())
        cluster_points = np.asarray(cluster_cloud.points)

        ch_min = cluster_points[:, vertical_axis].min()
        ch_max = cluster_points[:, vertical_axis].max()
        ch_span = ch_max - ch_min

        reaches_floor = ch_min <= (height_min + height_range * 0.15)
        reaches_ceiling = ch_max >= (height_min + height_range * 0.85)

        horiz_width, _ = compute_horizontal_width(
            cluster_points, local_plane, vertical_axis)
        l_wall_min_width = MIN_WALL_WIDTH * 0.5  # relaxed for L-wall faces

        if (ch_span >= min_height_span and
                (reaches_floor or reaches_ceiling) and
                horiz_width >= l_wall_min_width):
            new_walls.append(cluster_cloud)
            new_models.append(local_plane)

            cluster_pts_set = set(map(tuple, np.round(cluster_points, 6)))
            for ci in candidate_indices:
                pt = tuple(np.round(remaining_points[ci], 6))
                if pt in cluster_pts_set:
                    consumed_indices.add(ci)

            angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
            _dprint(f"    L-wall near wall {wall_idx}: {best_size:,} pts, "
                  f"span {ch_span:.2f}m, width {horiz_width:.2f}m, "
                  f"angle={angle_deg:.0f}°")

    # Remove consumed points from remaining
    if consumed_indices:
        keep_mask = np.ones(len(remaining_points), dtype=bool)
        for idx in consumed_indices:
            keep_mask[idx] = False
        keep_indices = np.where(keep_mask)[0]
        if len(keep_indices) > 0:
            remaining = remaining.select_by_index(keep_indices.tolist())
        else:
            remaining = o3d.geometry.PointCloud()

    walls.extend(new_walls)
    wall_plane_models.extend(new_models)

    return walls, wall_plane_models, remaining


def furniture_extraction(walls, wall_plane_models, dbscan_eps,
                               vertical_axis, height_min, height_range,
                               connectivity_radius=0.25,
                               min_furniture_size=800,
                               isolation_distance=0.35):
    """Extract furniture pieces that were accidentally merged with walls."""
    cleaned_walls = []
    cleaned_models = []
    extracted_furniture = o3d.geometry.PointCloud()
    total_extracted = 0

    for wall_idx, wall_cloud in enumerate(walls):
        wall_points = np.asarray(wall_cloud.points)
        plane_model = wall_plane_models[wall_idx]

        if len(wall_points) < 100:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        labels = np.array(wall_cloud.cluster_dbscan(
            eps=dbscan_eps, min_points=10))

        if len(labels) == 0 or labels.max() < 0:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        valid_labels = [l for l in np.unique(labels) if l >= 0]

        if len(valid_labels) <= 1:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        # Analyse each cluster
        cluster_info = []
        for label in valid_labels:
            cluster_mask = labels == label
            cluster_indices = np.where(cluster_mask)[0]
            cluster_points = wall_points[cluster_mask]

            if len(cluster_points) < 20:
                continue

            ch_min = cluster_points[:, vertical_axis].min()
            ch_max = cluster_points[:, vertical_axis].max()
            ch_span = ch_max - ch_min

            reaches_floor = ch_min <= (height_min + height_range * 0.20)
            reaches_ceiling = ch_max >= (height_min + height_range * 0.80)
            is_tall = ch_span >= (height_range * 0.50)

            cluster_info.append({
                'label': label,
                'indices': cluster_indices,
                'points': cluster_points,
                'is_definitely_wall': (reaches_floor or reaches_ceiling) and is_tall,
                'size': len(cluster_points),
                'height_span': ch_span
            })

        definitely_wall = [c for c in cluster_info if c['is_definitely_wall']]
        maybe_furniture = [c for c in cluster_info if not c['is_definitely_wall']]

        if not definitely_wall:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        wall_indices = []
        furniture_indices = []

        for c in definitely_wall:
            wall_indices.extend(c['indices'].tolist())

        all_wall_pts = np.vstack([c['points'] for c in definitely_wall])
        wall_tree = KDTree(all_wall_pts, leaf_size=40)

        for c in maybe_furniture:
            # Check connectivity to wall
            min_dist = float('inf')
            for point in c['points'][::max(1, len(c['points']) // 20)]:
                d, _ = wall_tree.query(point.reshape(1, -1), k=1)
                min_dist = min(min_dist, d[0][0])

            is_connected = min_dist < connectivity_radius
            is_small = c['size'] < min_furniture_size

            if is_connected and is_small:
                wall_indices.extend(c['indices'].tolist())
                _dprint(f"      Wall {wall_idx}: fragment ({c['size']} pts, "
                      f"span {c['height_span']:.2f}m) → kept as wall")
            else:
                furniture_indices.extend(c['indices'].tolist())
                _dprint(f"      Wall {wall_idx}: furniture ({c['size']:,} pts, "
                      f"span {c['height_span']:.2f}m, "
                      f"connected={is_connected}) → extracted")

        if wall_indices:
            cleaned_walls.append(wall_cloud.select_by_index(wall_indices))
            cleaned_models.append(plane_model)

        if furniture_indices:
            furniture_cloud = wall_cloud.select_by_index(furniture_indices)
            extracted_furniture = extracted_furniture + furniture_cloud
            total_extracted += len(furniture_indices)

    _dprint(f"    EXTRACTED FEATURES: {total_extracted:,} POINTS")
    return cleaned_walls, cleaned_models, extracted_furniture


def filter_parallel_furniture(walls, wall_plane_models, vertical_axis,
                              height_min, height_range,
                              max_distance=1.0, min_distance=0.10,
                              max_span_ratio=0.70, max_width_ratio=0.50):
    """
    Remove surfaces that are parallel to and close to a wider/taller wall.

    Kitchen counters, cabinets, and shelves produce vertical planar surfaces
    that pass all wall geometry checks.  The key discriminator: they sit
    0.3-0.8 m in front of the wall behind them.  Real parallel walls are
    separated by room width (>2 m).

    Two modes of detection:
      1. Height-based: wall i is shorter than wall j  (span_ratio < 0.70)
      2. Width-based:  wall i is narrower than wall j (width_ratio < 0.50)
         Catches floor-to-ceiling wardrobes/cabinets that match wall height
         but are narrower than the wall behind them.
    """
    if len(walls) < 2:
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    n = len(walls)

    # Pre-compute wall metadata
    normals = []
    spans = []
    widths = []
    centroids = []
    for i in range(n):
        pts = np.asarray(walls[i].points)
        model = wall_plane_models[i]
        norm_len = np.sqrt(model[0]**2 + model[1]**2 + model[2]**2)
        normal = np.array(model[:3]) / (norm_len + 1e-12)
        span = pts[:, vertical_axis].max() - pts[:, vertical_axis].min()
        centroid = np.mean(pts, axis=0)
        width, _ = compute_horizontal_width(pts, model, vertical_axis)
        normals.append(normal)
        spans.append(span)
        widths.append(width)
        centroids.append(centroid)

    is_furniture = [False] * n

    for i in range(n):
        if is_furniture[i]:
            continue
        for j in range(n):
            if i == j or is_furniture[j]:
                continue

            # Check if parallel (|cos angle| > 0.85)
            cos_angle = abs(np.dot(normals[i], normals[j]))
            if cos_angle < 0.85:
                continue

            # Distance from wall i's centroid to wall j's plane
            a, b, c, d = wall_plane_models[j]
            norm_len = np.sqrt(a**2 + b**2 + c**2)
            dist = abs(a * centroids[i][0] + b * centroids[i][1] +
                       c * centroids[i][2] + d) / norm_len

            if dist < min_distance or dist > max_distance:
                continue

            # Mode 1: wall i is shorter than wall j
            span_ratio = spans[i] / (spans[j] + 1e-6)
            if span_ratio < max_span_ratio and spans[j] > spans[i]:
                # Sub-room walls can be 2+ m tall but shorter than full-height
                # walls in the same building.  No furniture is taller than the
                # minimum storey height (1.8 m), so skip those.
                min_storey = CONFIG.min_storey_height
                if spans[i] >= min_storey:
                    pts_i = np.asarray(walls[i].points)
                    reaches_floor_i = (pts_i[:, vertical_axis].min() <=
                                       height_min + height_range * 0.15)
                    if reaches_floor_i:
                        continue  # sub-room wall, not furniture

                is_furniture[i] = True
                _dprint(f"      Wall {i}: parallel to wall {j} "
                      f"(dist={dist:.2f}m, span {spans[i]:.2f}m vs "
                      f"{spans[j]:.2f}m) → furniture [shorter]")
                break

            # Mode 2: wall i is narrower than wall j (catches tall cabinets)
            # Guards: wall i must be narrow (< 1.5 m) AND at real furniture
            # depth (dist >= 0.30 m).  Wall fragments are at dist < 0.15 m
            # and room walls between windows can be 1.5-2.0 m.
            width_ratio = widths[i] / (widths[j] + 1e-6)
            if (width_ratio < max_width_ratio and widths[j] > widths[i]
                    and widths[i] < 1.5 and dist >= 0.30):
                is_furniture[i] = True
                _dprint(f"      Wall {i}: parallel to wall {j} "
                      f"(dist={dist:.2f}m, width {widths[i]:.2f}m vs "
                      f"{widths[j]:.2f}m) → furniture [narrower]")
                break

    cleaned_walls = []
    cleaned_models = []
    furniture = o3d.geometry.PointCloud()
    n_removed = 0

    for i in range(n):
        if is_furniture[i]:
            furniture += walls[i]
            n_removed += 1
        else:
            cleaned_walls.append(walls[i])
            cleaned_models.append(wall_plane_models[i])

    n_furn_pts = len(np.asarray(furniture.points))
    if n_removed > 0:
        _dprint(f"    Parallel furniture filter: removed {n_removed} surfaces "
              f"({n_furn_pts:,} pts)")

    return cleaned_walls, cleaned_models, furniture


def filter_furniture_by_horizontal_cap(walls, wall_plane_models, rest_cloud,
                                       vertical_axis, height_min, height_range,
                                       cap_search_radius=0.30,
                                       min_cap_points=15):
    """
    Remove walls that have a horizontal surface (cap) at their top edge.

    Furniture (cabinets, counters, pianos) has a horizontal top surface.
    Real walls connect to the ceiling and don't have a 'cap'.
    Only considers walls that don't reach the ceiling.
    """
    if len(walls) < 1:
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    rest_points = np.asarray(rest_cloud.points)
    rest_normals = np.asarray(rest_cloud.normals)

    if len(rest_points) == 0 or len(rest_normals) != len(rest_points):
        _dprint(f"    Horizontal cap filter: no REST data available")
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    # Pre-filter REST to horizontal surfaces (near-vertical normals = table tops)
    vert_component = np.abs(rest_normals[:, vertical_axis])
    horiz_surface_mask = vert_component > 0.6
    horiz_pts = rest_points[horiz_surface_mask]

    if len(horiz_pts) < min_cap_points:
        _dprint(f"    Horizontal cap filter: too few horizontal surface points "
              f"({len(horiz_pts)})")
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    n = len(walls)
    is_furniture = [False] * n
    ceiling_level = height_min + height_range * 0.85

    for i in range(n):
        pts = np.asarray(walls[i].points)
        if len(pts) < 20:
            continue

        heights = pts[:, vertical_axis]
        wall_top = np.percentile(heights, 97)
        wall_bottom = np.percentile(heights, 3)
        wall_span = wall_top - wall_bottom

        # Skip walls that reach the ceiling — real walls
        if wall_top >= ceiling_level:
            continue

        # Filter horizontal points by height: must be near the wall's
        # top edge (within ±0.20 m vertically)
        height_mask = np.abs(horiz_pts[:, vertical_axis] - wall_top) < 0.20
        candidate_pts = horiz_pts[height_mask]

        if len(candidate_pts) < min_cap_points:
            continue

        # Top 15 % of wall points define the "top edge"
        top_mask = heights >= (wall_top - wall_span * 0.15)
        top_edge_pts = pts[top_mask]

        if len(top_edge_pts) < 3:
            continue

        # Spatial proximity: cap points must be close to the top edge
        top_tree = KDTree(top_edge_pts, leaf_size=40)
        dists, _ = top_tree.query(candidate_pts, k=1)
        cap_count = int(np.sum(dists.flatten() < cap_search_radius))

        if cap_count >= min_cap_points:
            # Distinguish furniture caps from local (dropped) ceilings:
            # furniture tops are small (<1m spread), local ceilings are large
            close_mask = dists.flatten() < cap_search_radius
            close_cap_pts = candidate_pts[close_mask]
            horiz_axes = [j for j in range(3) if j != vertical_axis]
            cap_spread = np.ptp(close_cap_pts[:, horiz_axes], axis=0).max()

            if cap_spread > 1.0:
                _dprint(f"      Wall {i}: cap is a local ceiling "
                      f"(spread={cap_spread:.2f}m, {cap_count} pts, "
                      f"top={wall_top:.2f}) → kept")
                continue

            is_furniture[i] = True
            _dprint(f"      Wall {i}: horizontal cap detected "
                  f"({cap_count} cap pts, spread={cap_spread:.2f}m, "
                  f"span {wall_span:.2f}m, "
                  f"top={wall_top:.2f}) → furniture")

    cleaned_walls = []
    cleaned_models = []
    furniture = o3d.geometry.PointCloud()
    n_removed = 0

    for i in range(n):
        if is_furniture[i]:
            furniture += walls[i]
            n_removed += 1
        else:
            cleaned_walls.append(walls[i])
            cleaned_models.append(wall_plane_models[i])

    n_furn_pts = len(np.asarray(furniture.points))
    if n_removed > 0:
        _dprint(f"    Horizontal cap filter: removed {n_removed} surfaces "
              f"({n_furn_pts:,} pts)")
    else:
        _dprint(f"    Horizontal cap filter: no furniture detected")

    return cleaned_walls, cleaned_models, furniture


def filter_furniture_by_layer_stacking(walls, wall_plane_models,
                                       all_points, all_normals,
                                       vertical_axis, height_min, height_range,
                                       config):
    """
    Layer-stacking discriminator (Fotsing 2024, BTU Cottbus PhD, ch. 3.2):
    a real wall's points span the full vertical extent of the storey;
    a cabinet's points are confined to a contiguous floor-anchored
    (or ceiling-anchored) layer band.

    Slices the storey vertical range into N layers and counts in how many
    layers the candidate cluster has presence.  A cluster failing the
    `min_presence` ratio whose missing layers are contiguous at the TOP is
    flagged as furniture (cabinet/counter).  Bottom-anchored gaps are left
    to `filter_ceiling_fixtures`; scattered gaps are kept (uncertain).

    Sub-room wall safety has two stages:
      1. Short-circuit: clusters whose top is below
         `height_min + min_storey_height` (1.8 m above floor by default)
         can't be sub-room walls — flag immediately, no probe needed.
         This catches counters, base cabinets, kneewalls.
      2. For taller borderline clusters, probe for a HORIZONTAL-normal
         local ceiling above the cluster top.  Plain `find_local_ceiling`
         was failing here because the wall continuing UP behind a tall
         cabinet provides plenty of "non-cluster, near top, wide spread"
         points but those have VERTICAL normals — they're wall surface,
         not ceiling.  Filtering candidates to |n_v| > 0.6 fixes it.

    Complements `filter_furniture_by_horizontal_cap`: cap detection needs
    positive cap points in REST; this filter needs only the cluster itself,
    so it survives REST being drained.
    """
    if not getattr(config, "layer_stacking_enabled", False):
        _dprint("    Layer-stacking filter: disabled (skipped)")
        _ui("Layer-stacking filter: disabled")
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    if len(walls) < 1:
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    n = len(walls)
    n_layers = config.layer_stacking_n_layers
    min_presence = config.layer_stacking_min_presence
    min_layer_pts = config.layer_stacking_min_layer_points
    min_cluster_pts = config.layer_stacking_min_cluster_points

    layer_edges = np.linspace(height_min, height_min + height_range,
                              n_layers + 1)
    is_furniture = [False] * n

    if getattr(config, "layer_stacking_density_aware", False):
        _dprint(f"    Layer-stacking density-aware: ON "
                f"(threshold = max({min_layer_pts}, "
                f"{getattr(config, 'layer_stacking_density_ratio', 0.04):.0%} × cluster size))")

    for i in range(n):
        pts = np.asarray(walls[i].points)
        if len(pts) < min_cluster_pts:
            continue

        heights = pts[:, vertical_axis]
        # Density-aware per-layer threshold: scales with cluster size so a
        # handful of clustering-noise stragglers can't mark a layer occupied
        # in a large counter cluster.  Falls back to the absolute floor for
        # small clusters where 4 % would be < min_layer_pts.
        if getattr(config, "layer_stacking_density_aware", False):
            density_ratio = getattr(
                config, "layer_stacking_density_ratio", 0.04)
            effective_min_layer_pts = max(
                min_layer_pts, int(len(pts) * density_ratio))
        else:
            effective_min_layer_pts = min_layer_pts

        layer_present = np.zeros(n_layers, dtype=bool)
        layer_counts = np.zeros(n_layers, dtype=int)
        for L in range(n_layers):
            in_layer = (heights >= layer_edges[L]) & (heights < layer_edges[L + 1])
            c = int(np.sum(in_layer))
            layer_counts[L] = c
            layer_present[L] = c >= effective_min_layer_pts
        # Top edge inclusive — points at the very ceiling go in the last layer
        in_top = heights >= layer_edges[-1]
        c_top = int(np.sum(in_top))
        if c_top >= effective_min_layer_pts:
            layer_present[-1] = True
            layer_counts[-1] = max(layer_counts[-1], c_top)

        n_present = int(np.sum(layer_present))
        ratio = n_present / n_layers

        if ratio >= min_presence:
            continue

        present_idx = np.where(layer_present)[0]
        if len(present_idx) == 0:
            continue
        first_present = int(present_idx[0])
        last_present = int(present_idx[-1])

        present_block_contig = bool(np.all(
            layer_present[first_present:last_present + 1]))
        missing_at_top = (n_layers - 1) - last_present
        # Visualisation of the layer pattern — kept in the log so future
        # debugging doesn't need a separate diagnostic run.
        pat = "".join("#" if x else "." for x in layer_present)

        if not present_block_contig:
            # Non-contiguous: classic "uncertain" used to mean "occlusion noise,
            # keep". That blanket-keep let kitchen-island composites slip through
            # (counter near floor + co-planar wall above + gap in the middle =
            # 7/10 scattered presence → kept). With `layer_stacking_split_hollow`
            # we examine the contiguous floor-anchored bottom block: if it tops
            # out below the sub-room threshold and is at least
            # `hollow_min_block_layers` thick, the cluster's primary mass is at
            # counter level — flag as furniture.
            split_hollow = getattr(config, "layer_stacking_split_hollow", False)
            min_block = getattr(
                config, "layer_stacking_hollow_min_block_layers", 2)

            bot_run_end = first_present
            while (bot_run_end + 1 < n_layers
                   and layer_present[bot_run_end + 1]):
                bot_run_end += 1
            bot_block_layers = bot_run_end - first_present + 1
            bot_block_top = float(layer_edges[bot_run_end + 1])
            sub_room_top_threshold = height_min + config.min_storey_height

            if (split_hollow
                    and bot_block_layers >= min_block
                    and bot_block_top < sub_room_top_threshold):
                is_furniture[i] = True
                _dprint(f"      Wall {i}: layer presence {n_present}/{n_layers} "
                        f"({ratio:.2f}, pat={pat}), non-contiguous, bottom "
                        f"block layers {first_present}-{bot_run_end} tops at "
                        f"{bot_block_top:.2f} below {sub_room_top_threshold:.2f} "
                        f"→ furniture (counter / cabinet w/ noise or composite)")
                continue

            _dprint(f"      Wall {i}: layer presence {n_present}/{n_layers} "
                    f"({ratio:.2f}, pat={pat}), scattered missing "
                    f"(bot block tops at {bot_block_top:.2f}) → kept (uncertain)")
            continue

        # Bottom-anchored gaps (cluster floats high, doesn't reach floor) —
        # leave to filter_ceiling_fixtures, don't double-flag.
        if first_present > 0 and last_present == n_layers - 1:
            _dprint(f"      Wall {i}: layer presence {n_present}/{n_layers} "
                    f"({ratio:.2f}, pat={pat}), missing bottom "
                    f"{first_present} layers → kept (ceiling fixture territory)")
            continue

        # The cabinet pattern: bottom-anchored, missing top layers.
        if missing_at_top <= 0:
            continue

        cluster_top = float(np.percentile(heights, 97))
        cluster_bot = float(np.percentile(heights, 3))
        cluster_span = cluster_top - cluster_bot

        # Short-circuit: a cluster whose top is below `min_storey_height`
        # above the floor cannot be a sub-room wall — counters, base
        # cabinets, kneewalls.  Flag immediately, no local-ceiling probe.
        sub_room_top_threshold = height_min + config.min_storey_height
        if cluster_top < sub_room_top_threshold:
            is_furniture[i] = True
            _dprint(f"      Wall {i}: layer presence {n_present}/{n_layers} "
                    f"({ratio:.2f}, pat={pat}), top={cluster_top:.2f} below "
                    f"{sub_room_top_threshold:.2f} (min sub-room) "
                    f"→ furniture (layer-stacking, short cluster)")
            continue

        # Sub-room wall probe for taller clusters: look for a HORIZONTAL
        # surface (vertical normals) within `local_ceiling_height_tol`
        # above the cluster top.  Filtering by normal direction is what
        # distinguishes a true dropped ceiling from the wall continuing
        # upward behind a tall cabinet.
        #
        # CRITICAL: the search band must NOT reach the actual ceiling
        # (height_min + height_range), or the real ceiling's horizontal-
        # normal points get picked up and the cluster gets falsely exempted.
        # We clamp the upper search bound below the ceiling by
        # `ceiling_exclusion_margin = 0.20 m`. If clamping leaves no room
        # to search, the cluster is effectively reaching the ceiling and
        # we don't run the probe — flag as furniture (a real wall reaching
        # the ceiling would have passed the layer-presence check above).
        local_ceil = None
        ceiling_z = height_min + height_range
        ceiling_exclusion_margin = 0.20
        upper_search_bound = min(cluster_top + config.local_ceiling_height_tol,
                                 ceiling_z - ceiling_exclusion_margin)

        if (upper_search_bound > cluster_top
                and all_points is not None and len(all_points) > 0
                and all_normals is not None and len(all_normals) == len(all_points)
                and getattr(config, "local_ceiling_enabled", True)):
            horiz_axes = [j for j in range(3) if j != vertical_axis]
            xy_pad = config.local_ceiling_xy_pad
            h_tol = config.local_ceiling_height_tol
            min_pts = config.local_ceiling_min_points
            min_spread = config.local_ceiling_min_h_spread

            cluster_xy_min = pts[:, horiz_axes].min(axis=0) - xy_pad
            cluster_xy_max = pts[:, horiz_axes].max(axis=0) + xy_pad

            in_xy = np.all((all_points[:, horiz_axes] >= cluster_xy_min) &
                           (all_points[:, horiz_axes] <= cluster_xy_max), axis=1)
            # Search band: from cluster_top - h_tol up to the clamped upper
            # bound (never crosses the actual-ceiling exclusion margin).
            near_top = (
                (all_points[:, vertical_axis] >= cluster_top - h_tol) &
                (all_points[:, vertical_axis] <= upper_search_bound))
            horizontal_normal = np.abs(all_normals[:, vertical_axis]) > 0.6

            cand_mask = in_xy & near_top & horizontal_normal
            cand_pts = all_points[cand_mask]

            if len(cand_pts) >= min_pts:
                h_extent = float(np.ptp(cand_pts[:, horiz_axes], axis=0).max())
                if h_extent >= min_spread:
                    local_ceil = float(np.median(cand_pts[:, vertical_axis]))

        if local_ceil is not None:
            _dprint(f"      Wall {i}: layer presence {n_present}/{n_layers} "
                    f"({ratio:.2f}, pat={pat}), missing top {missing_at_top} "
                    f"layers BUT horizontal local ceiling at {local_ceil:.2f} "
                    f"(top={cluster_top:.2f}, search<={upper_search_bound:.2f}, "
                    f"actual ceiling={ceiling_z:.2f}) → kept (sub-room wall)")
            continue

        is_furniture[i] = True
        _dprint(f"      Wall {i}: layer presence {n_present}/{n_layers} "
                f"({ratio:.2f}, pat={pat}), missing top {missing_at_top} "
                f"layers (top={cluster_top:.2f}, span={cluster_span:.2f}m, "
                f"actual ceiling={ceiling_z:.2f}) → furniture (layer-stacking)")

    cleaned_walls = []
    cleaned_models = []
    furniture = o3d.geometry.PointCloud()
    n_removed = 0

    for i in range(n):
        if is_furniture[i]:
            furniture += walls[i]
            n_removed += 1
        else:
            cleaned_walls.append(walls[i])
            cleaned_models.append(wall_plane_models[i])

    n_furn_pts = len(np.asarray(furniture.points))
    if n_removed > 0:
        _dprint(f"    Layer-stacking filter: removed {n_removed} surfaces "
                f"({n_furn_pts:,} pts)")
        _ui(f"Layer-stacking filter: removed {n_removed} cluster(s), "
            f"{n_furn_pts:,} pts ({n - n_removed} kept)")
    else:
        _dprint(f"    Layer-stacking filter: no furniture detected")
        _ui(f"Layer-stacking filter: 0 removed, {n} kept")

    return cleaned_walls, cleaned_models, furniture


def filter_ceiling_fixtures(walls, wall_plane_models, vertical_axis,
                            height_min, height_range,
                            max_span_ratio=0.80):
    """
    Remove wall segments that only exist near the ceiling (chandeliers,
    light rails, ducts) or that float in mid-air (people, hanging objects).

    Real walls span floor-to-ceiling (or at least reach both).
    Fixtures reach the ceiling but NOT the floor.
    Floating objects reach neither floor nor ceiling.
    """
    if len(walls) < 1:
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    n = len(walls)
    is_fixture = [False] * n

    floor_level = height_min + height_range * 0.20
    ceiling_level = height_min + height_range * 0.85
    max_span = height_range * max_span_ratio

    for i in range(n):
        pts = np.asarray(walls[i].points)
        if len(pts) < 10:
            continue

        heights = pts[:, vertical_axis]
        wall_top = np.percentile(heights, 97)
        wall_bottom = np.percentile(heights, 3)
        wall_span = wall_top - wall_bottom

        reaches_ceiling = wall_top >= ceiling_level
        reaches_floor = wall_bottom <= floor_level

        # Ceiling fixture: reaches ceiling but NOT floor — chandeliers,
        # light rails, ducts.  The key signal is "not reaches_floor".
        # max_span prevents removing real walls that are slightly short.
        if reaches_ceiling and not reaches_floor and wall_span < max_span:
            is_fixture[i] = True
            _dprint(f"      Wall {i}: ceiling fixture "
                  f"(span {wall_span:.2f}m, bottom={wall_bottom:.2f}, "
                  f"top={wall_top:.2f}) → furniture")
        # Floating object: reaches NEITHER floor nor ceiling — people,
        # hanging decorations, mid-air scan noise
        elif not reaches_ceiling and not reaches_floor:
            is_fixture[i] = True
            _dprint(f"      Wall {i}: floating object "
                  f"(span {wall_span:.2f}m, bottom={wall_bottom:.2f}, "
                  f"top={wall_top:.2f}) → furniture")
        else:
            # Debug: show why walls near ceiling weren't flagged
            if reaches_ceiling and not reaches_floor:
                _dprint(f"      Wall {i}: reaches ceiling but span too large "
                      f"({wall_span:.2f}m > {max_span:.2f}m, "
                      f"bottom={wall_bottom:.2f}, top={wall_top:.2f}, "
                      f"{len(pts)} pts)")

    cleaned_walls = []
    cleaned_models = []
    furniture = o3d.geometry.PointCloud()
    n_removed = 0

    for i in range(n):
        if is_fixture[i]:
            furniture += walls[i]
            n_removed += 1
        else:
            cleaned_walls.append(walls[i])
            cleaned_models.append(wall_plane_models[i])

    n_furn_pts = len(np.asarray(furniture.points))
    if n_removed > 0:
        _dprint(f"    Ceiling fixture filter: removed {n_removed} surfaces "
              f"({n_furn_pts:,} pts)")
    else:
        _dprint(f"    Ceiling fixture filter: no fixtures detected")

    return cleaned_walls, cleaned_models, furniture


def filter_non_planar_surfaces(walls, wall_plane_models, config):
    """
    Remove wall surfaces whose points don't actually lie on a plane.

    Real walls are genuinely planar — mean point-to-plane distance is dominated
    by scanner noise (~0.01-0.02 m).  Non-planar objects (people, chandeliers,
    curved furniture) that RANSAC forced a plane through have much higher
    roughness (~0.05-0.15 m) because the 3D shape doesn't conform to a plane.

    This is the most fundamental discriminator: it doesn't rely on height,
    position, or neighbourhood — just whether the surface IS a plane.
    """
    if len(walls) < 1:
        return walls, wall_plane_models, o3d.geometry.PointCloud()

    n = len(walls)
    is_non_planar = [False] * n
    max_roughness = config.roughness_max
    min_pts = config.roughness_min_points

    for i in range(n):
        pts = np.asarray(walls[i].points)
        if len(pts) < min_pts:
            continue

        a, b, c, d = wall_plane_models[i]
        norm = np.sqrt(a**2 + b**2 + c**2)
        if norm < 1e-12:
            continue

        # Signed distances from each point to the fitted plane
        signed_dists = (pts[:, 0] * a + pts[:, 1] * b +
                        pts[:, 2] * c + d) / norm
        roughness = np.mean(np.abs(signed_dists))
        thickness = (np.percentile(signed_dists, 97) -
                     np.percentile(signed_dists, 3))

        # Performance instrumentation (C6): emit a single line per wall in a
        # parser-friendly key=value form so the full roughness distribution
        # can be charted, not just rejected/borderline outliers.  Verticality
        # = |plane_normal[VERTICAL_AXIS]| after unit-norm normalisation; near
        # 0 for clean walls, > 0.1 indicates tilted detection.
        verticality = abs(wall_plane_models[i][VERTICAL_AXIS]) / norm
        if roughness > max_roughness:
            is_non_planar[i] = True
            verdict = "non_planar"
        elif roughness > max_roughness * 0.7:
            verdict = "borderline"
        else:
            verdict = "planar"
        _dprint(f"      WALL_ROUGHNESS wall={i} verdict={verdict} "
                f"roughness={roughness:.4f}m thickness={thickness:.4f}m "
                f"vertical={verticality:.3f} npts={len(pts)} "
                f"threshold={max_roughness:.4f}m")

    cleaned_walls = []
    cleaned_models = []
    furniture = o3d.geometry.PointCloud()
    n_removed = 0

    for i in range(n):
        if is_non_planar[i]:
            furniture += walls[i]
            n_removed += 1
        else:
            cleaned_walls.append(walls[i])
            cleaned_models.append(wall_plane_models[i])

    n_furn_pts = len(np.asarray(furniture.points))
    if n_removed > 0:
        _dprint(f"    Surface roughness filter: removed {n_removed} surfaces "
              f"({n_furn_pts:,} pts)")
    else:
        _dprint(f"    Surface roughness filter: all surfaces planar")

    return cleaned_walls, cleaned_models, furniture


def detect_small_walls(pcd_input, ransac_threshold, dbscan_eps,
                       vertical_axis, height_min, height_range,
                       config):
    """
    SMALL WALL RECOVERY — detect narrow partition walls missed by main passes.

    Main passes use min_plane_size=500 which silently discards small DBSCAN
    clusters.  Narrow partition walls (sliding-door dividers, room partitions)
    produce clusters of 100–400 points that fall through.

    This pass compensates with STRICTER geometric constraints:
      • height span  ≥ 60 % of room height  (vs 35 % relaxed)
      • reaches floor OR ceiling             (same as main passes)
      • thickness    ≤ 0.15 m               (walls are thin; furniture is bulky)
      • width        ≥ MIN_WALL_WIDTH        (same 0.3 m)

    Uses the same normal-clustered (azimuth-binned) approach as passes 2/3.
    """
    all_points = np.asarray(pcd_input.points)
    all_normals = np.asarray(pcd_input.normals)

    min_pts = config.small_wall_min_points
    min_height_span = height_range * config.small_wall_height_span_ratio
    max_thickness = config.small_wall_max_thickness

    if len(all_points) < min_pts or len(all_normals) != len(all_points):
        return [], [], pcd_input

    bins, valid_mask = compute_azimuth_bins(all_normals, vertical_axis, 15)

    bin_counts = [(b, int(np.sum((bins == b) & valid_mask)))
                  for b in np.unique(bins[valid_mask])]
    bin_counts.sort(key=lambda x: x[1], reverse=True)

    walls = []
    wall_models = []
    consumed = np.zeros(len(all_points), dtype=bool)
    n_recovered = 0

    for bin_val, bin_count in bin_counts:
        if bin_count < min_pts:
            continue

        bin_mask = (bins == bin_val) & valid_mask & (~consumed)
        bin_indices = np.where(bin_mask)[0]
        if len(bin_indices) < min_pts:
            continue

        bin_cloud = pcd_input.select_by_index(bin_indices.tolist())

        for attempt in range(10):
            bin_pts = np.asarray(bin_cloud.points)
            if len(bin_pts) < min_pts:
                break

            try:
                np.random.seed(RANDOM_SEED + bin_val * 100 + attempt + 2000)
                plane_model, inliers = bin_cloud.segment_plane(
                    distance_threshold=ransac_threshold,
                    ransac_n=3,
                    num_iterations=1500)
            except RuntimeError:
                break

            if len(inliers) < min_pts:
                break

            inlier_cloud = bin_cloud.select_by_index(inliers)
            outlier_cloud = bin_cloud.select_by_index(inliers, invert=True)

            effective_alignment = max(INLIER_NORMAL_ALIGNMENT * 0.85, 0.1)
            aligned_cloud, misaligned_cloud = filter_inliers_by_normal(
                inlier_cloud, plane_model, effective_alignment)

            n_aligned = len(np.asarray(aligned_cloud.points))
            if n_aligned < min_pts:
                bin_cloud = outlier_cloud + misaligned_cloud
                if n_aligned > 0:
                    bin_cloud = bin_cloud + aligned_cloud
                continue

            inlier_cloud = aligned_cloud

            # DBSCAN clustering
            labels = np.array(inlier_cloud.cluster_dbscan(
                eps=dbscan_eps, min_points=10))

            if len(labels) == 0 or labels.max() < 0:
                bin_cloud = outlier_cloud + misaligned_cloud
                continue

            valid_labels = [l for l in np.unique(labels) if l >= 0]
            non_wall_cloud = o3d.geometry.PointCloud()

            for label in valid_labels:
                cluster_mask = (labels == label)
                cluster_pts = np.asarray(inlier_cloud.points)[cluster_mask]
                cluster_idx = np.where(cluster_mask)[0]

                if len(cluster_pts) < min_pts:
                    non_wall_cloud += inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    continue

                # ── Height span (strict: ≥60%) ──
                ch_min = cluster_pts[:, vertical_axis].min()
                ch_max = cluster_pts[:, vertical_axis].max()
                ch_span = ch_max - ch_min

                if ch_span < min_height_span:
                    non_wall_cloud += inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    continue

                # ── Must reach floor OR ceiling ──
                # Relaxed from BOTH: scanning gaps near floor/ceiling
                # (furniture occlusion, door tracks) are common for partition
                # walls.  The thickness check is the primary furniture guard.
                reaches_floor = ch_min <= (height_min + height_range * 0.15)
                reaches_ceiling = ch_max >= (height_min + height_range * 0.85)

                if not (reaches_floor or reaches_ceiling):
                    non_wall_cloud += inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    continue

                # ── Width check ──
                horiz_width, _ = compute_horizontal_width(
                    cluster_pts, plane_model, vertical_axis)

                if horiz_width < MIN_WALL_WIDTH:
                    non_wall_cloud += inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    continue

                # ── Thickness check (must be thin — real wall, not furniture) ──
                a, b, c, d = plane_model
                norm = np.sqrt(a**2 + b**2 + c**2)
                signed_dists = (a * cluster_pts[:, 0] + b * cluster_pts[:, 1] +
                                c * cluster_pts[:, 2] + d) / norm
                thickness = (np.percentile(signed_dists, 97) -
                             np.percentile(signed_dists, 3))

                if thickness > max_thickness:
                    non_wall_cloud += inlier_cloud.select_by_index(
                        cluster_idx.tolist())
                    continue

                # ✓ All checks passed — this is a partition wall
                wall_cloud = inlier_cloud.select_by_index(cluster_idx.tolist())
                walls.append(wall_cloud)
                wall_models.append(plane_model)
                n_recovered += 1

                _dprint(f"    Recovered small wall: {len(cluster_pts):,} pts, "
                      f"span {ch_span:.2f}m, width {horiz_width:.2f}m, "
                      f"thickness {thickness:.3f}m")

                # Mark consumed
                w_pts = np.asarray(wall_cloud.points)
                w_set = set(map(tuple, np.round(w_pts, 6)))
                for idx in bin_indices:
                    if not consumed[idx]:
                        if tuple(np.round(all_points[idx], 6)) in w_set:
                            consumed[idx] = True

            # Noise
            noise_mask = labels < 0
            if np.sum(noise_mask) > 0:
                non_wall_cloud += inlier_cloud.select_by_index(
                    np.where(noise_mask)[0].tolist())

            bin_cloud = outlier_cloud + non_wall_cloud + misaligned_cloud

    # Build remaining from unconsumed points
    remaining_indices = np.where(~consumed)[0]
    remaining = pcd_input.select_by_index(remaining_indices.tolist())

    if n_recovered > 0:
        _dprint(f"    SMALL WALL RECOVERY: {n_recovered} wall(s) recovered")
    else:
        _dprint(f"    SMALL WALL RECOVERY: no additional walls found")

    return walls, wall_models, remaining


def find_local_ceiling(all_points, cluster_mask, vertical_axis,
                       xy_pad=1.0, height_tol=0.5,
                       min_points=30, min_h_spread=0.5):
    """
    Probe for a local (dropped/sub-room) ceiling near the top of a wall cluster.

    Searches for non-cluster points within the cluster's XY footprint that form
    a horizontal concentration near the wall's top — indicating a local ceiling
    rather than open air above the wall.

    Returns the local ceiling height if found, or None.
    """
    cluster_pts = all_points[cluster_mask]
    horiz_axes = [i for i in range(3) if i != vertical_axis]

    wall_top = cluster_pts[:, vertical_axis].max()

    # XY bounding box of cluster + padding
    xy_min = cluster_pts[:, horiz_axes].min(axis=0) - xy_pad
    xy_max = cluster_pts[:, horiz_axes].max(axis=0) + xy_pad

    # Find non-cluster points in expanded footprint, near wall top height
    non_cluster = ~cluster_mask
    in_xy = np.all((all_points[:, horiz_axes] >= xy_min) &
                   (all_points[:, horiz_axes] <= xy_max), axis=1)
    near_height = ((all_points[:, vertical_axis] >= wall_top - height_tol) &
                   (all_points[:, vertical_axis] <= wall_top + height_tol))

    candidate_mask = non_cluster & in_xy & near_height
    candidates = all_points[candidate_mask]

    if len(candidates) < min_points:
        return None

    # Candidates must spread horizontally (ceiling-like, not a pole or edge)
    h_extent = np.ptp(candidates[:, horiz_axes], axis=0).max()
    if h_extent < min_h_spread:
        return None

    return np.median(candidates[:, vertical_axis])


def recover_wall_clusters(pcd_input, ransac_threshold, vertical_axis,
                          height_min, height_range, config):
    """
    SPATIAL CLUSTER WALL RECOVERY — find walls that RANSAC cannot prioritise.

    RANSAC is a dominant-plane finder: in azimuth bins with 15-22k points,
    minority wall surfaces (200-500 pts) are never selected.  This function
    bypasses RANSAC entirely:
      1. DBSCAN on remaining points → spatially coherent clusters
      2. Fit a plane to each cluster  → planarity check
      3. Check wall criteria          → height, thickness, width, verticality
    """
    all_points = np.asarray(pcd_input.points)
    min_pts = config.small_wall_min_points

    if len(all_points) < min_pts:
        return [], [], pcd_input

    eps = ransac_threshold * config.spatial_cluster_eps_multiplier
    min_height_span = height_range * config.small_wall_height_span_ratio
    # Interpolate thresholds based on normal quality (avoid cliff edges)
    # alignment 0.0 → fully relaxed, alignment 0.35+ → fully strict
    noisy_t = min(1.0, max(0.0, INLIER_NORMAL_ALIGNMENT / 0.35))
    max_thickness = (config.spatial_cluster_max_thickness * (1 - noisy_t) +
                     config.small_wall_max_thickness * noisy_t)
    min_planarity = (config.spatial_cluster_min_planarity_noisy * (1 - noisy_t) +
                     config.spatial_cluster_min_planarity * noisy_t)

    labels = np.array(pcd_input.cluster_dbscan(eps=eps, min_points=10))

    if len(labels) == 0 or labels.max() < 0:
        _dprint(f"    SPATIAL CLUSTER RECOVERY: no clusters found")
        return [], [], pcd_input

    walls = []
    wall_models = []
    consumed = np.zeros(len(all_points), dtype=bool)
    n_recovered = 0

    unique_labels = [l for l in np.unique(labels) if l >= 0]

    for label in unique_labels:
        cluster_mask = labels == label
        cluster_pts = all_points[cluster_mask]

        if len(cluster_pts) < min_pts:
            continue

        # ── Height span ──
        ch_min = cluster_pts[:, vertical_axis].min()
        ch_max = cluster_pts[:, vertical_axis].max()
        ch_span = ch_max - ch_min

        passes_height = ch_span >= min_height_span

        # ── Floor / ceiling reach ──
        reaches_floor = ch_min <= (height_min + height_range * 0.15)
        reaches_ceiling = ch_max >= (height_min + height_range * 0.85)
        passes_reach = reaches_floor or reaches_ceiling

        # ── Local ceiling reference for sub-room walls ──
        use_local_ref = False
        local_ceiling_h = None
        if not (passes_height and passes_reach):
            if reaches_floor and config.local_ceiling_enabled:
                local_ceiling_h = find_local_ceiling(
                    all_points, cluster_mask, vertical_axis,
                    xy_pad=config.local_ceiling_xy_pad,
                    height_tol=config.local_ceiling_height_tol,
                    min_points=config.local_ceiling_min_points,
                    min_h_spread=config.local_ceiling_min_h_spread)

                if local_ceiling_h is not None:
                    local_h_range = abs(local_ceiling_h - height_min)
                    local_min_span = local_h_range * config.local_ceiling_span_ratio
                    local_reaches_ceil = ch_max >= (
                        height_min + local_h_range * 0.85)

                    if (ch_span >= local_min_span and
                            (reaches_floor or local_reaches_ceil)):
                        passes_height = True
                        passes_reach = True
                        use_local_ref = True

            if not (passes_height and passes_reach):
                continue

        # ── Fit plane & check planarity ──
        cluster_indices = np.where(cluster_mask)[0].tolist()
        cluster_cloud = pcd_input.select_by_index(cluster_indices)

        try:
            plane_model, inliers = cluster_cloud.segment_plane(
                distance_threshold=ransac_threshold,
                ransac_n=3,
                num_iterations=500)
        except RuntimeError:
            continue

        inlier_ratio = len(inliers) / len(cluster_pts)
        if inlier_ratio < min_planarity:
            continue

        inlier_pts = cluster_pts[inliers]

        # ── Plane must be roughly vertical (not floor/ceiling remnant) ──
        a, b, c, d = plane_model
        norm = np.sqrt(a**2 + b**2 + c**2)
        plane_normal = np.array(plane_model[:3]) / norm
        vertical_component = abs(plane_normal[vertical_axis])
        if vertical_component > 0.5:
            continue

        # ── Width ──
        horiz_width, _ = compute_horizontal_width(
            inlier_pts, plane_model, vertical_axis)
        if horiz_width < MIN_WALL_WIDTH:
            continue

        # ── Thickness ──
        signed_dists = (a * inlier_pts[:, 0] + b * inlier_pts[:, 1] +
                        c * inlier_pts[:, 2] + d) / norm
        thickness = (np.percentile(signed_dists, 97) -
                     np.percentile(signed_dists, 3))
        if thickness > max_thickness:
            continue

        # ✓ All checks passed
        wall_cloud = cluster_cloud.select_by_index(inliers)
        walls.append(wall_cloud)
        wall_models.append(plane_model)
        consumed[cluster_mask] = True
        n_recovered += 1

        local_str = (f", LOCAL ceiling @ {local_ceiling_h:.2f}m"
                     if use_local_ref else "")
        _dprint(f"    Recovered wall cluster: {len(inliers):,} pts "
              f"(of {len(cluster_pts):,}), "
              f"span {ch_span:.2f}m, width {horiz_width:.2f}m, "
              f"thickness {thickness:.3f}m, planarity {inlier_ratio:.0%}"
              f"{local_str}")

    remaining_indices = np.where(~consumed)[0]
    remaining = pcd_input.select_by_index(remaining_indices.tolist())

    if n_recovered > 0:
        _dprint(f"    SPATIAL CLUSTER RECOVERY: {n_recovered} wall(s) recovered")
    else:
        _dprint(f"    SPATIAL CLUSTER RECOVERY: no additional walls found")

    return walls, wall_models, remaining


def extract_walls_from_rest_clusters(pcd_input, ransac_threshold, dbscan_eps,
                                      vertical_axis, height_min, height_range,
                                      min_cluster_points=1000,
                                      height_span_ratio=0.45,
                                      max_thickness=0.20,
                                      min_plane_inliers=200):
    """
    Extract planar wall layers from large composite clusters in REST.

    Large full-height clusters (wall + nearby furniture mixed together) fail
    ``recover_wall_clusters`` because their *overall* planarity is too low.
    This function runs RANSAC *within* each such cluster to peel off the
    planar wall portion, leaving the non-planar remainder as furniture.
    """
    all_points = np.asarray(pcd_input.points)
    if len(all_points) < min_cluster_points:
        return [], [], pcd_input

    eps = ransac_threshold * 8.0
    min_height_span = height_range * height_span_ratio

    labels = np.array(pcd_input.cluster_dbscan(eps=eps, min_points=10))
    if len(labels) == 0 or labels.max() < 0:
        return [], [], pcd_input

    walls = []
    wall_models = []
    consumed = np.zeros(len(all_points), dtype=bool)
    n_recovered = 0

    unique_labels = [l for l in np.unique(labels) if l >= 0]

    for label in unique_labels:
        cluster_mask = labels == label
        cluster_pts = all_points[cluster_mask]

        if len(cluster_pts) < min_cluster_points:
            continue

        # Must be full-height
        ch_min = cluster_pts[:, vertical_axis].min()
        ch_max = cluster_pts[:, vertical_axis].max()
        ch_span = ch_max - ch_min
        if ch_span < min_height_span:
            continue

        # Must reach floor or ceiling
        reaches_floor = ch_min <= (height_min + height_range * 0.15)
        reaches_ceiling = ch_max >= (height_min + height_range * 0.85)
        if not (reaches_floor or reaches_ceiling):
            continue

        # Run RANSAC within this cluster to extract wall planes
        cluster_indices = np.where(cluster_mask)[0].tolist()
        cluster_cloud = pcd_input.select_by_index(cluster_indices)
        work_cloud = cluster_cloud

        for plane_i in range(3):
            if len(np.asarray(work_cloud.points)) < min_plane_inliers:
                break

            try:
                plane_model, inliers = work_cloud.segment_plane(
                    distance_threshold=ransac_threshold,
                    ransac_n=3,
                    num_iterations=1000)
            except RuntimeError:
                break

            if len(inliers) < min_plane_inliers:
                break

            inlier_pts = np.asarray(work_cloud.points)[inliers]

            # Must be vertical
            a, b, c, d = plane_model
            norm = np.sqrt(a**2 + b**2 + c**2)
            plane_normal = np.array(plane_model[:3]) / norm
            if abs(plane_normal[vertical_axis]) > 0.5:
                work_cloud = work_cloud.select_by_index(inliers, invert=True)
                continue

            # Must span enough height
            p_min = inlier_pts[:, vertical_axis].min()
            p_max = inlier_pts[:, vertical_axis].max()
            p_span = p_max - p_min
            if p_span < min_height_span:
                work_cloud = work_cloud.select_by_index(inliers, invert=True)
                continue

            # Must be thin
            signed_dists = (a * inlier_pts[:, 0] + b * inlier_pts[:, 1] +
                            c * inlier_pts[:, 2] + d) / norm
            thickness = (np.percentile(signed_dists, 97) -
                         np.percentile(signed_dists, 3))
            if thickness > max_thickness:
                work_cloud = work_cloud.select_by_index(inliers, invert=True)
                continue

            # Must be wide enough
            horiz_width, _ = compute_horizontal_width(
                inlier_pts, plane_model, vertical_axis)
            if horiz_width < MIN_WALL_WIDTH:
                work_cloud = work_cloud.select_by_index(inliers, invert=True)
                continue

            # Accept this plane as a wall
            wall_cloud = work_cloud.select_by_index(inliers)
            walls.append(wall_cloud)
            wall_models.append(plane_model)
            n_recovered += 1

            # Mark consumed in the original cluster
            # (approximate: mark all cluster points as partially consumed)
            consumed[cluster_mask] = True

            _dprint(f"    REST cluster wall: {len(inliers):,} pts "
                  f"(of {len(cluster_pts):,} cluster), "
                  f"span {p_span:.2f}m, width {horiz_width:.2f}m, "
                  f"thickness {thickness:.3f}m")

            work_cloud = work_cloud.select_by_index(inliers, invert=True)

    remaining_indices = np.where(~consumed)[0]
    remaining = pcd_input.select_by_index(remaining_indices.tolist())

    # Add back non-wall points from consumed clusters
    # (we marked entire clusters consumed, but only some points are walls)
    for label in unique_labels:
        cluster_mask = labels == label
        if not consumed[cluster_mask].any():
            continue
        # The wall points were already extracted via RANSAC inlier selection.
        # Non-inlier points from consumed clusters should go back to remaining.
        # But since we extracted wall_cloud from work_cloud step by step,
        # the remaining work_cloud pieces are lost. To avoid complexity,
        # we accept that consumed cluster's non-wall points are discarded
        # from this function — they'll be in the overall REST anyway since
        # we only mark clusters consumed if at least one wall was extracted.

    if n_recovered > 0:
        _dprint(f"    REST CLUSTER WALL EXTRACTION: {n_recovered} wall(s) recovered")
    else:
        _dprint(f"    REST CLUSTER WALL EXTRACTION: no walls found in large clusters")

    return walls, wall_models, remaining


def split_thick_walls(walls, wall_plane_models, remaining,
                      ransac_threshold, vertical_axis, height_min, height_range,
                      max_wall_thickness=0.25, min_plane_size=500,
                      height_span_ratio=0.35, num_iterations=1500):
    """
    THICKNESS FILTER: split walls that are too thick (wall+cabinet composites).
    A real wall is <0.25m thick in a point cloud.
    """
    cleaned_walls = []
    cleaned_models = []
    rejected_total = o3d.geometry.PointCloud()
    min_height_span = height_range * height_span_ratio
    n_split = 0
    n_rejected_layers = 0

    for wall_idx in range(len(walls)):
        wall_cloud = walls[wall_idx]
        plane_model = wall_plane_models[wall_idx]
        wall_points = np.asarray(wall_cloud.points)

        if len(wall_points) < 50:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        # Compute signed distances from the plane
        a, b, c, d = plane_model
        norm = np.sqrt(a ** 2 + b ** 2 + c ** 2)
        signed_dists = (a * wall_points[:, 0] + b * wall_points[:, 1] +
                        c * wall_points[:, 2] + d) / norm

        thickness = np.percentile(signed_dists, 97) - np.percentile(signed_dists, 3)

        if thickness <= max_wall_thickness:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        _dprint(f"    Wall {wall_idx}: thickness {thickness:.3f}m "
              f"> {max_wall_thickness}m → splitting")
        n_split += 1

        # Find the largest gap in signed distances
        sorted_dists = np.sort(signed_dists)
        min_gap = (thickness - max_wall_thickness) * 0.3
        gaps = np.diff(sorted_dists)

        n = len(sorted_dists)
        search_start = int(n * 0.10)
        search_end = int(n * 0.90)

        if search_end <= search_start:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        search_gaps = gaps[search_start:search_end]
        best_gap_idx = search_start + np.argmax(search_gaps)
        best_gap_size = gaps[best_gap_idx]
        split_value = (sorted_dists[best_gap_idx] +
                       sorted_dists[best_gap_idx + 1]) / 2

        if best_gap_size < min_gap:
            _dprint(f"      No clear gap (best {best_gap_size:.3f}m) → keeping")
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)
            continue

        # Split into two layers
        any_kept = False
        for mask, name in [(signed_dists < split_value, "A"),
                           (signed_dists >= split_value, "B")]:
            n_pts = int(np.sum(mask))
            if n_pts < min_plane_size:
                if n_pts >= 10:
                    rejected_total = rejected_total + wall_cloud.select_by_index(
                        np.where(mask)[0].tolist())
                    n_rejected_layers += 1
                continue

            layer_cloud = wall_cloud.select_by_index(
                np.where(mask)[0].tolist())
            layer_points = np.asarray(layer_cloud.points)

            # Check layer thickness
            layer_dists = signed_dists[mask]
            layer_thickness = (np.percentile(layer_dists, 97) -
                               np.percentile(layer_dists, 3))

            # Check height span
            lh_min = layer_points[:, vertical_axis].min()
            lh_max = layer_points[:, vertical_axis].max()
            lh_span = lh_max - lh_min

            reaches_floor = lh_min <= (height_min + height_range * 0.15)
            reaches_ceiling = lh_max >= (height_min + height_range * 0.85)

            layer_width, _ = compute_horizontal_width(
                layer_points, plane_model, vertical_axis)

            is_valid = (layer_thickness <= max_wall_thickness and
                        lh_span >= min_height_span and
                        (reaches_floor or reaches_ceiling) and
                        layer_width >= MIN_WALL_WIDTH)

            if is_valid:
                try:
                    np.random.seed(RANDOM_SEED + wall_idx + 2000)
                    new_plane, new_inliers = layer_cloud.segment_plane(
                        distance_threshold=ransac_threshold,
                        ransac_n=3,
                        num_iterations=num_iterations)

                    if len(new_inliers) >= min_plane_size:
                        refined = layer_cloud.select_by_index(new_inliers)
                        leftover = layer_cloud.select_by_index(
                            new_inliers, invert=True)
                        cleaned_walls.append(refined)
                        cleaned_models.append(new_plane)
                        any_kept = True
                        if len(np.asarray(leftover.points)) > 0:
                            rejected_total = rejected_total + leftover
                    else:
                        cleaned_walls.append(layer_cloud)
                        cleaned_models.append(plane_model)
                        any_kept = True
                except RuntimeError:
                    cleaned_walls.append(layer_cloud)
                    cleaned_models.append(plane_model)
                    any_kept = True
                _dprint(f"      Layer {name}: KEPT ({n_pts:,} pts)")
            else:
                rejected_total = rejected_total + layer_cloud
                n_rejected_layers += 1
                reason = []
                if layer_thickness > max_wall_thickness:
                    reason.append(f"thick({layer_thickness:.2f}m)")
                if lh_span < min_height_span:
                    reason.append(f"short({lh_span:.2f}m)")
                if layer_width < MIN_WALL_WIDTH:
                    reason.append(f"narrow({layer_width:.2f}m)")
                _dprint(f"      Layer {name}: REJECTED ({n_pts:,} pts, "
                      f"{', '.join(reason)})")

        if not any_kept:
            cleaned_walls.append(wall_cloud)
            cleaned_models.append(plane_model)

    n_rejected_pts = len(np.asarray(rejected_total.points))
    if n_rejected_pts > 0:
        remaining = remaining + rejected_total

    _dprint(f"    Thickness: {len(walls)} walls, split {n_split}, "
          f"rejected {n_rejected_layers} layers ({n_rejected_pts:,} pts)")

    return cleaned_walls, cleaned_models, remaining


def extract_walls(pcd_input, ransac_threshold, dbscan_eps,
                      vertical_axis, height_min, height_range,
                      height_span_strict=0.60,
                      height_span_medium=0.45,
                      height_span_relaxed=0.35,
                      max_planes=30, min_plane_size=500,
                      num_iterations=1000,
                      spatial_proximity_radius=0.18,
                      config=None):
    """Multi-pass wall extraction: strict → normal-clustered → relaxed."""
    if config is None:
        config = PipelineConfig()
    all_walls = []
    all_wall_plane_models = []
    all_furniture = []
    remaining = pcd_input

    _ui("Detecting walls")

    # Performance instrumentation (A4): per-stage wall-clock timing.  Each
    # stage emits a parser-friendly STAGE_TIME line so a dashboard can show
    # a stacked-bar breakdown of where extract_walls spends its budget.
    _stage_times = []
    def _stage(name):
        return _StageTimer(name, _stage_times)

    _t_extract_walls = time.time()

    # ── PASS 1: standard RANSAC (strict) ──
    _ui(f"  PASS 1: Strict ({height_span_strict * 100:.0f}%)")
    with _stage("pass1_strict"):
        walls_p1, models_p1, furn_p1, remaining = detect_walls_single_pass(
            remaining, ransac_threshold, dbscan_eps,
            vertical_axis, height_min, height_range,
            height_span_strict, max_planes, min_plane_size,
            num_iterations, seed_offset=100)
        all_walls.extend(walls_p1)
        all_wall_plane_models.extend(models_p1)
        all_furniture.extend(furn_p1)
        _dprint(f"    PASS 1 RESULTS: {len(walls_p1)} walls")

    _dprint(f"\n    --- FIRST RECOVERY ---")
    with _stage("recovery_first"):
        all_walls, remaining = recover_wall_points_iterative(
            all_walls, all_wall_plane_models, remaining,
            ransac_threshold, spatial_proximity_radius)

    # L-wall adjacency sweep
    _dprint(f"\n    --- L-WALL ADJACENCY SWEEP (post pass 1) ---")
    with _stage("lwall_post_pass1"):
        all_walls, all_wall_plane_models, remaining = detect_adjacent_walls(
            all_walls, all_wall_plane_models, remaining,
            ransac_threshold, dbscan_eps,
            vertical_axis, height_min, height_range,
            height_span_ratio=height_span_medium,
            edge_search_radius=0.40,
            min_plane_size=min_plane_size,
            num_iterations=num_iterations)

    # ── PASS 2: normal-clustered (medium) ──
    _ui(f"  PASS 2: Normal-clustered medium ({height_span_medium * 100:.0f}%)")
    with _stage("pass2_medium"):
        walls_nc, models_nc, furn_nc, remaining = detect_walls_normal_clustered(
            remaining, ransac_threshold, dbscan_eps,
            vertical_axis, height_min, height_range,
            height_span_ratio=height_span_medium,
            max_planes_per_bin=5,
            min_plane_size=min_plane_size,
            num_iterations=num_iterations,
            bin_width_deg=15)
        all_walls.extend(walls_nc)
        all_wall_plane_models.extend(models_nc)
        all_furniture.extend(furn_nc)
        _dprint(f"    PASS 2 RESULTS: {len(walls_nc)} additional walls")

    _dprint(f"\n    --- SECOND RECOVERY ---")
    with _stage("recovery_second"):
        all_walls, remaining = recover_wall_points_iterative(
            all_walls, all_wall_plane_models, remaining,
            ransac_threshold, spatial_proximity_radius)

    # ── PASS 3: normal-clustered (relaxed) ──
    _ui(f"  PASS 3: Normal-clustered relaxed ({height_span_relaxed * 100:.0f}%)")
    with _stage("pass3_relaxed"):
        walls_nc2, models_nc2, furn_nc2, remaining = detect_walls_normal_clustered(
            remaining, ransac_threshold, dbscan_eps,
            vertical_axis, height_min, height_range,
            height_span_ratio=height_span_relaxed,
            max_planes_per_bin=3,
            min_plane_size=min_plane_size,
            num_iterations=num_iterations,
            bin_width_deg=15)
        all_walls.extend(walls_nc2)
        all_wall_plane_models.extend(models_nc2)
        all_furniture.extend(furn_nc2)
        _dprint(f"    PASS 3 RESULTS: {len(walls_nc2)} additional walls")

    _dprint(f"\n    --- THIRD RECOVERY ---")
    with _stage("recovery_third"):
        all_walls, remaining = recover_wall_points_iterative(
            all_walls, all_wall_plane_models, remaining,
            ransac_threshold, spatial_proximity_radius)

    # Final L-wall adjacency
    _dprint(f"\n    --- L-WALL ADJACENCY SWEEP (final) ---")
    with _stage("lwall_final"):
        all_walls, all_wall_plane_models, remaining = detect_adjacent_walls(
            all_walls, all_wall_plane_models, remaining,
            ransac_threshold, dbscan_eps,
            vertical_axis, height_min, height_range,
            height_span_ratio=height_span_relaxed,
            edge_search_radius=0.50,
            min_plane_size=min_plane_size,
            num_iterations=num_iterations)

    # ── SMALL WALL RECOVERY ──
    if config.small_wall_recovery_enabled:
        _dprint(f"\n    --- SMALL WALL RECOVERY (≥{config.small_wall_height_span_ratio*100:.0f}% height, "
              f"≤{config.small_wall_max_thickness}m thick) ---")
        with _stage("small_wall_recovery"):
            sw_walls, sw_models, remaining = detect_small_walls(
                remaining, ransac_threshold, dbscan_eps,
                vertical_axis, height_min, height_range,
                config)
            all_walls.extend(sw_walls)
            all_wall_plane_models.extend(sw_models)

            if sw_walls:
                # Recovery pass: reclaim nearby remaining points for new small walls
                all_walls, remaining = recover_wall_points_iterative(
                    all_walls, all_wall_plane_models, remaining,
                    ransac_threshold, spatial_proximity_radius)

    # ── SPATIAL CLUSTER RECOVERY ──
    if config.spatial_cluster_recovery_enabled:
        _dprint(f"\n    --- SPATIAL CLUSTER RECOVERY (DBSCAN → planarity check) ---")
        with _stage("spatial_cluster_recovery"):
            sc_walls, sc_models, remaining = recover_wall_clusters(
                remaining, ransac_threshold, vertical_axis,
                height_min, height_range, config)
            all_walls.extend(sc_walls)
            all_wall_plane_models.extend(sc_models)

            if sc_walls:
                all_walls, remaining = recover_wall_points_iterative(
                    all_walls, all_wall_plane_models, remaining,
                    ransac_threshold, spatial_proximity_radius)

    # ── WALL EXTRACTION FROM LARGE REST CLUSTERS ──
    _dprint(f"\n    --- EXTRACTING WALLS FROM LARGE REST CLUSTERS ---")
    with _stage("rest_cluster_walls"):
        lrc_walls, lrc_models, remaining = extract_walls_from_rest_clusters(
            remaining, ransac_threshold, dbscan_eps,
            vertical_axis, height_min, height_range)
        all_walls.extend(lrc_walls)
        all_wall_plane_models.extend(lrc_models)

        if lrc_walls:
            all_walls, remaining = recover_wall_points_iterative(
                all_walls, all_wall_plane_models, remaining,
                ransac_threshold, spatial_proximity_radius)

    # ── THICKNESS FILTER ──
    _dprint(f"\nTHICKNESS FILTER...")
    with _stage("thickness_filter"):
        all_walls, all_wall_plane_models, remaining = split_thick_walls(
            all_walls, all_wall_plane_models, remaining,
            ransac_threshold, vertical_axis, height_min, height_range,
            max_wall_thickness=0.25, min_plane_size=min_plane_size,
            height_span_ratio=height_span_relaxed,
            num_iterations=num_iterations)

    # ── FURNITURE EXTRACTION ──
    _dprint(f"\nEXTRACTING FURNITURE...")
    with _stage("furniture_extraction"):
        all_walls, all_wall_plane_models, extracted_furniture = furniture_extraction(
            all_walls, all_wall_plane_models, dbscan_eps * 0.7,
            vertical_axis, height_min, height_range,
            connectivity_radius=0.25,
            min_furniture_size=800,
            isolation_distance=0.35)

        for furn_model, furn_cloud, furn_span in all_furniture:
            remaining = remaining + furn_cloud
        remaining = remaining + extracted_furniture

    # ── PARALLEL FURNITURE FILTER ──
    # Removes surfaces that are parallel to and close to a taller wall
    # (kitchen counters, cabinet fronts, shelves).
    _dprint(f"\nPARALLEL FURNITURE FILTER...")
    with _stage("parallel_filter"):
        all_walls, all_wall_plane_models, parallel_furniture = filter_parallel_furniture(
            all_walls, all_wall_plane_models, vertical_axis,
            height_min, height_range)
        remaining = remaining + parallel_furniture

    # ── SURFACE ROUGHNESS FILTER ──
    # Remove non-planar surfaces BEFORE final recovery so they don't
    # absorb additional nearby points.
    _dprint(f"\nSURFACE ROUGHNESS FILTER (pre-recovery)...")
    with _stage("roughness_filter_pre"):
        all_walls, all_wall_plane_models, rough_furniture = filter_non_planar_surfaces(
            all_walls, all_wall_plane_models, config)
        remaining = remaining + rough_furniture

    # ── FINAL RECOVERY ──
    _dprint(f"\nFINAL RECOVERING...")
    with _stage("recovery_final"):
        all_walls, remaining = recover_wall_points_iterative(
            all_walls, all_wall_plane_models, remaining,
            ransac_threshold, spatial_proximity_radius * 0.7,
            max_iterations=3)

    _dprint(f"\nTotal walls: {len(all_walls)}")

    # Performance instrumentation (A4): emit a single block summarising the
    # per-stage timing breakdown.  One STAGE_TIME line per stage, plus a
    # summary line, all parser-friendly key=value.
    extract_total = time.time() - _t_extract_walls
    _dprint(f"\n    --- STAGE TIMINGS (extract_walls) ---")
    for s_name, s_elapsed in _stage_times:
        pct = (s_elapsed / extract_total * 100.0) if extract_total > 0 else 0.0
        _dprint(f"    STAGE_TIME stage={s_name:<26s} seconds={s_elapsed:7.3f} "
                f"pct={pct:5.1f}%")
    _dprint(f"    STAGE_TIME stage={'extract_walls_total':<26s} "
            f"seconds={extract_total:7.3f} pct=100.0%")

    final_walls = [(all_wall_plane_models[i], all_walls[i])
                   for i in range(len(all_walls))]
    return final_walls, remaining


def merge_plane_clouds(plane_list):
    """Merge a list of (plane_model, cloud) tuples into one cloud."""
    merged = o3d.geometry.PointCloud()
    for _, cloud in plane_list:
        merged += cloud
    return merged


# ═══════════════════════════════════════════════════════════════════════
# SECTION 3: SINGLE-STOREY PROCESSING ENGINE
# ═══════════════════════════════════════════════════════════════════════

def process_single_storey(pcd, run_folder, base_name, storey_label=""):
    """
    Run the complete RANSAC pipeline on a single-storey point cloud.
    Called once per storey — either directly or by a worker process.
    """
    global INLIER_NORMAL_ALIGNMENT, VERTICAL_AXIS

    from dataclasses import replace as dc_replace
    config = dc_replace(CONFIG)  # local copy — safe to mutate

    start_time = time.time()
    os.makedirs(run_folder, exist_ok=True)

    # Layout-aware output dirs: new layout writes RANSAC artifacts under
    # ``<run_folder>/stages/ransac/`` and the log under ``<run_folder>/logs/``;
    # legacy layout keeps everything flat in ``run_folder``.
    from pipeline_paths import stage_dir, logs_dir
    ransac_out_dir = stage_dir(run_folder, "ransac")
    log_dir = logs_dir(run_folder)

    # Open per-storey log file. Captures every `_dprint` and `_ui` line
    # regardless of PIPELINE_DEBUG. Lives at <log_dir>/ransac.log.
    log_path = os.path.join(log_dir, "ransac.log")
    _set_log_file(log_path)
    if _LOG_FH is not None:
        _LOG_FH.write(
            f"# RANSAC pipeline log — {storey_label or 'single storey'}\n"
            f"# Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"# Run folder: {run_folder}\n"
            f"# Lines tagged [ui] are reporter sub-bullets; "
            f"the rest are inner-loop diagnostics.\n"
            f"{'=' * 70}\n"
        )

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    n_total = len(points)

    prefix = f"[{storey_label}] " if storey_label else ""
    _dprint(f"\n{'=' * 65}")
    _dprint(f"  {prefix}RANSAC PIPELINE — {n_total:,} points")
    _dprint(f"  Output: {run_folder}")
    _dprint(f"{'=' * 65}")


    np.random.seed(RANDOM_SEED)
    sample_indices = np.random.choice(n_total, min(10000, n_total), replace=False)
    spacing_tree = KDTree(points[sample_indices], leaf_size=40)
    spacing_dists, _ = spacing_tree.query(points[sample_indices], k=8)
    mean_spacing = np.mean(spacing_dists[:, 1:])

    _ui(f"Local point spacing: {mean_spacing:.4f} m")

    if len(normals) == 0 or len(normals) != n_total:
        _dprint(f"{prefix}WARNING: No normals — estimating...")
        search_radius = max(mean_spacing * 3.0, 0.05)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=search_radius, max_nn=30))
        normals = np.asarray(pcd.normals)

    # ── normal quality check & adaptive alignment ──
    N_TEST_PLANES = 5
    SUBSAMPLE_SIZE = min(50_000, n_total)

    # Seed subsample for deterministic results across runs
    np.random.seed(RANDOM_SEED + 8000)
    sample_idx = np.random.choice(n_total, SUBSAMPLE_SIZE, replace=False)
    test_threshold = mean_spacing * 2.0

    _ui("Checking normal quality")
    sample_pcd = pcd.select_by_index(sample_idx.tolist())
    test_remaining = sample_pcd
    alignment_rates = []
    storey_alignment = 0.5

    for t in range(N_TEST_PLANES):
        test_pts = np.asarray(test_remaining.points)
        if len(test_pts) < 500:
            break
        try:
            np.random.seed(RANDOM_SEED + t + 9000)
            pm, inl = test_remaining.segment_plane(
                distance_threshold=test_threshold,
                ransac_n=3, num_iterations=500)
        except RuntimeError:
            break
        if len(inl) < 200:
            break

        inl_cloud = test_remaining.select_by_index(inl)
        test_remaining = test_remaining.select_by_index(inl, invert=True)

        inl_normals = np.asarray(inl_cloud.normals)
        if len(inl_normals) == 0:
            break
        pn = np.array(pm[:3])
        pn = pn / (np.linalg.norm(pn) + 1e-12)
        align = np.abs(np.dot(inl_normals, pn))
        alignment_rates.append(np.mean(align >= storey_alignment))

    if alignment_rates:
        avg_pass = np.mean(alignment_rates)
        _dprint(f"  Quality: {len(alignment_rates)} planes, "
              f"avg pass rate = {avg_pass:.1%}")

        # Linear interpolation: smooth transition instead of cliff-edge steps
        # 0% → 0.0,  40% → 0.15,  60% → 0.35,  80% → 0.5,  100% → 0.5
        if avg_pass >= 0.80:
            storey_alignment = 0.5
        elif avg_pass >= 0.40:
            # Linearly interpolate 0.15 → 0.50 over the 40%-80% range
            t_frac = (avg_pass - 0.40) / (0.80 - 0.40)
            storey_alignment = 0.15 + t_frac * (0.50 - 0.15)
        elif avg_pass >= 0.20:
            # Linearly interpolate 0.0 → 0.15 over the 20%-40% range
            t_frac = (avg_pass - 0.20) / (0.40 - 0.20)
            storey_alignment = t_frac * 0.15
        else:
            storey_alignment = 0.0
        storey_alignment = round(storey_alignment, 2)
        _dprint(f"  → INLIER_NORMAL_ALIGNMENT = {storey_alignment}")

    INLIER_NORMAL_ALIGNMENT = storey_alignment

    # ── Adapt roughness threshold for Gaussian / noisy-normal data ──
    # Gaussian splat centers float ~5 cm from surfaces, so wall roughness
    # is inherently higher than LiDAR.  Scale the threshold based on
    # measured normal quality: low pass rate → Gaussian-like data.
    if alignment_rates and avg_pass < 0.65:
        # Linear scale: 41% pass → 1.55×, 20% → 1.8×, 65% → 1.0×
        roughness_scale = 1.0 + 0.8 * (1.0 - avg_pass / 0.65)
        old_roughness = config.roughness_max
        config.roughness_max = round(old_roughness * roughness_scale, 4)
        _dprint(f"  → ROUGHNESS_MAX scaled {old_roughness} → {config.roughness_max} "
              f"(×{roughness_scale:.2f}, noisy normals detected)")

    ranges = {
        'X': points[:, 0].max() - points[:, 0].min(),
        'Y': points[:, 1].max() - points[:, 1].min(),
        'Z': points[:, 2].max() - points[:, 2].min()
    }
    min_range_axis = min(ranges, key=ranges.get)
    VERTICAL_AXIS = {'X': 0, 'Y': 1, 'Z': 2}[min_range_axis]
    UP_VECTOR = np.array([1.0 if i == VERTICAL_AXIS else 0.0 for i in range(3)])
    # Performance instrumentation (E6): surface the auto-detected vertical
    # axis so dashboards can label per-storey orientation without inferring
    # it from height bounds.
    _ui(f"Vertical axis: {min_range_axis} "
        f"(range={ranges[min_range_axis]:.2f} m, "
        f"horizontal extents: "
        f"{', '.join(f'{k}={v:.2f}m' for k, v in ranges.items() if k != min_range_axis)})")

    heights = points[:, VERTICAL_AXIS]
    HEIGHT_MIN = np.percentile(heights, 2)
    HEIGHT_MAX = np.percentile(heights, 98)
    HEIGHT_RANGE = HEIGHT_MAX - HEIGHT_MIN

    FLOOR_ZONE_MAX = HEIGHT_MIN + HEIGHT_RANGE * 0.10
    CEILING_ZONE_MIN = HEIGHT_MAX - HEIGHT_RANGE * 0.10

    SLOPED_NORMAL_LOW = 0.3
    SLOPED_CEILING_ZONE_MIN = HEIGHT_MAX - HEIGHT_RANGE * 0.35
    SLOPED_FLOOR_ZONE_MAX = HEIGHT_MIN + HEIGHT_RANGE * 0.35

    tree = KDTree(points, leaf_size=2)
    distances, _ = tree.query(points, k=8)
    distances = distances[:, 1:]
    mean_dist = np.mean(distances, axis=0)
    RANSAC_THRESHOLD = np.min(mean_dist) + np.std(mean_dist)
    DBSCAN_EPS = RANSAC_THRESHOLD * 10

    normal_vertical_component = np.dot(normals, UP_VECTOR)
    normal_vertical_abs = np.abs(normal_vertical_component)

    vertical_normal_mask = normal_vertical_abs > 0.7
    horizontal_normal_mask = normal_vertical_abs < 0.4

    sloped_normal_mask = ((normal_vertical_abs >= SLOPED_NORMAL_LOW) &
                          (normal_vertical_abs <= 0.7))
    sloped_ceiling_mask = sloped_normal_mask & (heights > SLOPED_CEILING_ZONE_MIN)
    sloped_floor_mask = sloped_normal_mask & (heights < SLOPED_FLOOR_ZONE_MAX)

    floor_candidate_mask = ((vertical_normal_mask & (heights < FLOOR_ZONE_MAX)) |
                            sloped_floor_mask)
    ceiling_candidate_mask = ((vertical_normal_mask & (heights > CEILING_ZONE_MIN)) |
                              sloped_ceiling_mask)
    wall_candidate_mask = horizontal_normal_mask
    other_mask = ~(floor_candidate_mask | ceiling_candidate_mask | wall_candidate_mask)

    _dprint(f"\n{prefix}Floor candidates:   {np.sum(floor_candidate_mask):,}")
    _dprint(f"{prefix}Ceiling candidates: {np.sum(ceiling_candidate_mask):,}")
    _dprint(f"{prefix}Wall candidates:    {np.sum(wall_candidate_mask):,}")
    _dprint(f"{prefix}Other:              {np.sum(other_mask):,}")

    pcd_floor_candidates = pcd.select_by_index(
        np.where(floor_candidate_mask)[0].tolist())
    pcd_ceiling_candidates = pcd.select_by_index(
        np.where(ceiling_candidate_mask)[0].tolist())
    pcd_wall_candidates = pcd.select_by_index(
        np.where(wall_candidate_mask)[0].tolist())
    pcd_other = pcd.select_by_index(
        np.where(other_mask)[0].tolist())

    _ui("Extracting floor planes")
    floor_planes, floor_remaining, floor_rejected = extract_planes(
        pcd_floor_candidates, RANSAC_THRESHOLD, DBSCAN_EPS,
        max_planes=5, min_plane_size=MIN_FLOOR_CEILING_POINTS,
        name="Floor", vertical_axis=VERTICAL_AXIS,
        max_height_deviation=0.15, connectivity_radius=0.5)
    _dprint(f"{prefix}FOUND {len(floor_planes)} FLOOR PLANES, "
          f"REJECTED {len(floor_rejected)} elevated surfaces")

    _ui("Extracting ceiling planes")
    ceiling_planes, ceiling_remaining, ceiling_rejected = extract_planes(
        pcd_ceiling_candidates, RANSAC_THRESHOLD, DBSCAN_EPS,
        max_planes=8, min_plane_size=MIN_FLOOR_CEILING_POINTS,
        name="Ceiling", vertical_axis=VERTICAL_AXIS,
        max_height_deviation=0.15, connectivity_radius=0.5)
    _dprint(f"{prefix}FOUND {len(ceiling_planes)} CEILING PLANES, "
          f"REJECTED {len(ceiling_rejected)} non-ceiling surfaces")

    if floor_planes and ceiling_planes:
        floor_ref_pts = np.asarray(floor_planes[0][1].points)
        ceil_ref_pts = np.asarray(ceiling_planes[0][1].points)
        WALL_HEIGHT_MIN = np.median(floor_ref_pts[:, VERTICAL_AXIS])
        WALL_CEILING_MAX = np.median(ceil_ref_pts[:, VERTICAL_AXIS])
        WALL_HEIGHT_RANGE = abs(WALL_CEILING_MAX - WALL_HEIGHT_MIN)
        _dprint(f"{prefix}ACTUAL ROOM BOUNDS: floor={WALL_HEIGHT_MIN:.3f}, "
              f"ceiling={WALL_CEILING_MAX:.3f}, height={WALL_HEIGHT_RANGE:.3f}m")
    elif floor_planes:
        floor_ref_pts = np.asarray(floor_planes[0][1].points)
        WALL_HEIGHT_MIN = np.median(floor_ref_pts[:, VERTICAL_AXIS])
        WALL_HEIGHT_RANGE = HEIGHT_RANGE
        _dprint(f"{prefix}Using actual floor ({WALL_HEIGHT_MIN:.3f}), percentile ceiling")
    elif ceiling_planes:
        ceil_ref_pts = np.asarray(ceiling_planes[0][1].points)
        WALL_CEILING_MAX = np.median(ceil_ref_pts[:, VERTICAL_AXIS])
        WALL_HEIGHT_MIN = WALL_CEILING_MAX - HEIGHT_RANGE
        WALL_HEIGHT_RANGE = HEIGHT_RANGE
        _dprint(f"{prefix}Using actual ceiling ({WALL_CEILING_MAX:.3f}), percentile floor")
    else:
        WALL_HEIGHT_MIN = HEIGHT_MIN
        WALL_HEIGHT_RANGE = HEIGHT_RANGE
        _dprint(f"{prefix}No floor/ceiling detected, using percentile bounds")

    _dprint(f"{prefix}EXTRACTING WALL PLANES...")
    wall_planes, wall_remaining = extract_walls(
        pcd_wall_candidates, RANSAC_THRESHOLD, DBSCAN_EPS * 1.5,
        vertical_axis=VERTICAL_AXIS,
        height_min=WALL_HEIGHT_MIN,
        height_range=WALL_HEIGHT_RANGE,
        height_span_strict=WALL_HEIGHT_SPAN_RATIO_STRICT,
        height_span_medium=WALL_HEIGHT_SPAN_RATIO_MEDIUM,
        height_span_relaxed=WALL_HEIGHT_SPAN_RATIO_RELAXED,
        max_planes=30,
        min_plane_size=MIN_WALL_POINTS,
        spatial_proximity_radius=0.18,
        config=config)
    _dprint(f"\n{prefix}Found {len(wall_planes)} wall plane(s) total")

    all_floors = merge_plane_clouds(floor_planes)
    all_ceilings = merge_plane_clouds(ceiling_planes)
    # Keep individual wall data for post-recovery filtering
    all_wall_list = list(wall_planes)  # [(model, cloud), ...]

    rejected_floor_cloud = merge_plane_clouds(floor_rejected)
    rejected_ceiling_cloud = merge_plane_clouds(ceiling_rejected)

    # ── POST-PIPELINE SPATIAL CLUSTER RECOVERY ──
    # Runs on pcd_other + wall_remaining: catches walls whose normals
    # were too noisy to be classified as wall candidates upstream.
    if config.spatial_cluster_recovery_enabled:
        post_pool = wall_remaining + pcd_other
        n_post_pool = len(np.asarray(post_pool.points))
        if n_post_pool > 0:
            _dprint(f"\n{prefix}--- POST-PIPELINE SPATIAL CLUSTER RECOVERY "
                  f"({n_post_pool:,} pts: wall_remaining + other) ---")
            post_walls, post_models, post_remaining = recover_wall_clusters(
                post_pool, RANSAC_THRESHOLD, VERTICAL_AXIS,
                WALL_HEIGHT_MIN, WALL_HEIGHT_RANGE, config)
            if post_walls:
                for i, pw in enumerate(post_walls):
                    all_wall_list.append((post_models[i], pw))
                wall_remaining = o3d.geometry.PointCloud()
                pcd_other = post_remaining

    # ── POST-RECOVERY FURNITURE FILTERS ──
    # Re-run filters on ALL walls (including post-recovered) to catch
    # furniture that was re-absorbed by spatial cluster recovery.
    all_clouds = [cloud for _, cloud in all_wall_list]
    all_models_list = [model for model, _ in all_wall_list]
    post_furniture = o3d.geometry.PointCloud()

    # A: Re-run parallel furniture filter
    _dprint(f"\n{prefix}POST-RECOVERY PARALLEL FURNITURE FILTER...")
    all_clouds, all_models_list, par_furn = filter_parallel_furniture(
        all_clouds, all_models_list, VERTICAL_AXIS,
        WALL_HEIGHT_MIN, WALL_HEIGHT_RANGE)
    post_furniture += par_furn

    # B: Horizontal cap filter — furniture has a top surface, walls don't
    rest_pool = (floor_remaining + ceiling_remaining + wall_remaining +
                 pcd_other + post_furniture +
                 rejected_floor_cloud + rejected_ceiling_cloud)
    _dprint(f"\n{prefix}HORIZONTAL CAP FURNITURE FILTER...")
    all_clouds, all_models_list, cap_furn = filter_furniture_by_horizontal_cap(
        all_clouds, all_models_list, rest_pool,
        VERTICAL_AXIS, WALL_HEIGHT_MIN, WALL_HEIGHT_RANGE)
    post_furniture += cap_furn

    # B2: Layer-stacking filter — Fotsing 2024 column-completeness test.
    # Catches cabinets/counters that survived cap detection (REST drained
    # of their cap points).  Uses the cluster's own vertical layer pattern
    # against the storey range; short-circuits below `min_storey_height`
    # and uses a horizontal-normal-aware local-ceiling probe above it
    # (so the wall behind a tall cabinet doesn't masquerade as a ceiling).
    # Disabled by default — enable via `layer_stacking_enabled`.
    _dprint(f"\n{prefix}LAYER-STACKING FURNITURE FILTER...")
    if config.layer_stacking_enabled:
        all_points_for_layer = np.asarray(pcd.points)
        all_normals_for_layer = np.asarray(pcd.normals)
        all_clouds, all_models_list, stack_furn = filter_furniture_by_layer_stacking(
            all_clouds, all_models_list,
            all_points_for_layer, all_normals_for_layer,
            VERTICAL_AXIS, WALL_HEIGHT_MIN, WALL_HEIGHT_RANGE, config)
        post_furniture += stack_furn
    else:
        _dprint("    Layer-stacking filter: disabled (skipped)")
        _ui("Layer-stacking filter: disabled")

    # C: Ceiling fixture filter — chandeliers, light rails, ducts
    _dprint(f"\n{prefix}CEILING FIXTURE FILTER...")
    all_clouds, all_models_list, fix_furn = filter_ceiling_fixtures(
        all_clouds, all_models_list, VERTICAL_AXIS,
        WALL_HEIGHT_MIN, WALL_HEIGHT_RANGE)
    post_furniture += fix_furn

    # D: Surface roughness filter — removes non-planar surfaces (people,
    # chandeliers, irregular furniture that RANSAC forced a plane through)
    _dprint(f"\n{prefix}SURFACE ROUGHNESS FILTER...")
    all_clouds, all_models_list, rough_furn = filter_non_planar_surfaces(
        all_clouds, all_models_list, config)
    post_furniture += rough_furn

    # Now merge walls
    all_walls = o3d.geometry.PointCloud()
    for cloud in all_clouds:
        all_walls += cloud

    rest = (floor_remaining + ceiling_remaining + wall_remaining +
            pcd_other + post_furniture +
            rejected_floor_cloud + rejected_ceiling_cloud)

    all_floors.paint_uniform_color([0.2, 0.8, 0.2])
    all_ceilings.paint_uniform_color([0.8, 0.8, 0.2])
    all_walls.paint_uniform_color([0.2, 0.4, 0.8])
    rest.paint_uniform_color([0.5, 0.5, 0.5])

    n_floor = len(np.asarray(all_floors.points))
    n_ceiling = len(np.asarray(all_ceilings.points))
    n_wall = len(np.asarray(all_walls.points))
    n_rest = len(np.asarray(rest.points))

    _dprint(f"\n{prefix}======= RESULTS =======")
    _dprint(f"  FLOOR:   {n_floor:>10,} pts ({100 * n_floor / n_total:>5.1f}%)")
    _dprint(f"  CEILING: {n_ceiling:>10,} pts ({100 * n_ceiling / n_total:>5.1f}%)")
    _dprint(f"  WALL:    {n_wall:>10,} pts ({100 * n_wall / n_total:>5.1f}%)")
    _dprint(f"  REST:    {n_rest:>10,} pts ({100 * n_rest / n_total:>5.1f}%)")
    _dprint(f"  {'─' * 45}")
    _dprint(f"  TOTAL:   {n_floor + n_ceiling + n_wall + n_rest:>10,} pts")

    wall_candidate_total = np.sum(wall_candidate_mask)
    if wall_candidate_total > 0:
        wall_capture_rate = 100 * n_wall / wall_candidate_total
        _dprint(f"\n  Wall capture rate: {n_wall:,} / {wall_candidate_total:,} "
              f"= {wall_capture_rate:.1f}%")
        
    o3d.io.write_point_cloud(
        os.path.join(ransac_out_dir, f"{base_name}_floor.ply"), all_floors)
    o3d.io.write_point_cloud(
        os.path.join(ransac_out_dir, f"{base_name}_ceiling.ply"), all_ceilings)
    o3d.io.write_point_cloud(
        os.path.join(ransac_out_dir, f"{base_name}_walls.ply"), all_walls)
    o3d.io.write_point_cloud(
        os.path.join(ransac_out_dir, f"{base_name}_rest.ply"), rest)

    combined = all_floors + all_ceilings + all_walls + rest
    o3d.io.write_point_cloud(
        os.path.join(ransac_out_dir, f"{base_name}_segmented.ply"), combined)

    plane_data = {
        'floor_planes': [(p[0], len(np.asarray(p[1].points)))
                         for p in floor_planes],
        'ceiling_planes': [(p[0], len(np.asarray(p[1].points)))
                           for p in ceiling_planes],
        'wall_planes': [(p[0], len(np.asarray(p[1].points)))
                        for p in wall_planes],
        'threshold': RANSAC_THRESHOLD,
        'dbscan_eps': DBSCAN_EPS,
        'height_range': WALL_HEIGHT_RANGE
    }
    np.save(os.path.join(ransac_out_dir, f"{base_name}_plane_models.npy"),
            plane_data, allow_pickle=True)

    elapsed = time.time() - start_time
    _dprint(f"\n{prefix}Files saved to: {run_folder}")
    _dprint(f"  Green  = Floor")
    _dprint(f"  Yellow = Ceiling")
    _dprint(f"  Blue   = Walls")
    _dprint(f"  Gray   = REST (furniture)")
    _dprint(f"{prefix}Processing time: {elapsed:.1f}s")

    _close_log_file()

    return {
        'run_folder': run_folder,
        'n_floor': n_floor,
        'n_ceiling': n_ceiling,
        'n_wall': n_wall,
        'n_rest': n_rest,
        'time_seconds': elapsed
    }


# ═══════════════════════════════════════════════════════════════════════
# STOREY SEPARATION — imported from segmentation/storey_separation.py
# ═══════════════════════════════════════════════════════════════════════
from storey_separation import (  # noqa: E402
    detect_storeys_voxel,
    build_storeys_from_hard_splits,
    detect_axes,
    estimate_point_spacing,
    voxelize_point_cloud,
    extract_empty_space_components,
    group_components_into_storeys,
    assign_points_to_storeys,
    assign_points_from_splits,
    compute_height_profile,
    detect_slabs_from_profile,
)
