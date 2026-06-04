"""
Region Growing — Room Segmentation & Surface Area Computation
==============================================================
2D grid-based flood-fill room segmentation using morphological
barriers (walls, ceiling gaps, doorway bottlenecks).

Usage:
    from segmentation.region_growing import run_room_segmentation
    from segmentation.config import SegmentationConfig

    result = run_room_segmentation("path/to/run_folder", "scan_name")

    # Or with custom config:
    config = SegmentationConfig(min_room_area_m2=1.0, bottleneck_enabled=False)
    result = run_room_segmentation("path/to/run_folder", "scan_name", config=config)
"""

import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay, KDTree
import glob
import json
import os
import sys


_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

_PREPROCESSING_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "preprocessing")
if _PREPROCESSING_DIR not in sys.path:
    sys.path.insert(1, _PREPROCESSING_DIR)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("segmentation_config",
                                      os.path.join(_SCRIPT_DIR, "config.py"))
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SegmentationConfig = _mod.SegmentationConfig

from file_loader import load_point_cloud

# Reporter plumbing — lines prefixed with _UI_MARKER are surfaced as rich
# bullets by pipeline_ui.Reporter; everything else is captured to the log.
_UI_MARKER = "\x1eUI\x1e"

def _ui(msg: str) -> None:
    print(f"{_UI_MARKER}{msg}", flush=True)


def points_to_grid(pts_2d, origin, grid_res, rows, cols):
    """Rasterize 2D points into a binary occupancy grid."""
    grid = np.zeros((rows, cols), dtype=bool)
    ci = np.clip(((pts_2d[:, 0] - origin[0]) / grid_res).astype(int), 0, cols - 1)
    ri = np.clip(((pts_2d[:, 1] - origin[1]) / grid_res).astype(int), 0, rows - 1)
    grid[ri, ci] = True
    return grid


def grid_cells_to_2d_points(room_labels, region_id, origin, grid_res):
    """Convert grid cells belonging to a region back to 2D coordinates."""
    rows, cols = np.where(room_labels == region_id)
    x = cols * grid_res + origin[0] + grid_res / 2
    y = rows * grid_res + origin[1] + grid_res / 2
    return np.column_stack([x, y])


def compute_adaptive_alpha(points_2d, k=6, multiplier=3.0):
    """
    Compute a density-adaptive alpha value from local NN distances.

    Parameters
    ---------
    points_2d : ndarray (N, 2)
        2D point coordinates.
    k : int
        Number of nearest neighbours to sample for density estimation.
    multiplier : float
        Scale factor applied to the median NN distance.

    Returns
    float
        Alpha radius threshold for Delaunay filtering.
    """
    if len(points_2d) < k + 1:
        return multiplier * 0.05  # safe fallback

    sample_n = min(2000, len(points_2d))
    idx = np.random.choice(len(points_2d), sample_n, replace=False)
    tree = KDTree(points_2d)
    dists, _ = tree.query(points_2d[idx], k=k + 1)  # includes self
    median_nn = np.median(dists[:, 1:])  # exclude self-distance column 0
    return median_nn * multiplier


def compute_alpha_shape_area(points_2d, alpha=None, alpha_multiplier=3.0):
    """
    Compute the area of a 2D point set using alpha shape filtering
    on a Delaunay triangulation. Falls back to Convex Hull if alpha
    shape computation fails.

    Parameters
    ---------
    points_2d : ndarray (N, 2)
    alpha : float, optional
        Pre-computed alpha radius. If None, computed from mean edge length.
    alpha_multiplier : float
        Multiplier for mean edge length (only used when alpha is None).
    """
    if len(points_2d) < 3:
        return 0.0

    unique_pts = np.unique(points_2d, axis=0)
    if len(unique_pts) < 3:
        return 0.0

    try:
        tri = Delaunay(unique_pts)

        if alpha is None:
            edges = set()
            for simplex in tri.simplices:
                for i in range(3):
                    for j in range(i + 1, 3):
                        e = tuple(sorted([simplex[i], simplex[j]]))
                        edges.add(e)

            edge_lengths = [
                np.linalg.norm(unique_pts[e[0]] - unique_pts[e[1]]) for e in edges
            ]
            alpha = np.mean(edge_lengths) * alpha_multiplier

        area = 0.0
        for simplex in tri.simplices:
            pts = unique_pts[simplex]
            a = np.linalg.norm(pts[1] - pts[0])
            b = np.linalg.norm(pts[2] - pts[1])
            c = np.linalg.norm(pts[0] - pts[2])

            s = (a + b + c) / 2.0
            tri_area_sq = s * (s - a) * (s - b) * (s - c)

            if tri_area_sq <= 0:
                continue

            tri_area = np.sqrt(tri_area_sq)
            circumradius = (a * b * c) / (4.0 * tri_area)

            if circumradius < alpha:
                area += tri_area

        if area > 0:
            return area
    except Exception:
        pass

    try:
        hull = ConvexHull(unique_pts)
        return hull.volume
    except Exception:
        return 0.0


def detect_axes(all_pts):
    """
    auto detect vertical and horizontal axes from point cloud extent.
    Returns (vertical_axis_index, horizontal_axes_indices, axis_name).
    """
    ranges = {
        'X': all_pts[:, 0].max() - all_pts[:, 0].min(),
        'Y': all_pts[:, 1].max() - all_pts[:, 1].min(),
        'Z': all_pts[:, 2].max() - all_pts[:, 2].min()
    }
    min_range_axis = min(ranges, key=ranges.get)
    vertical_axis = {'X': 0, 'Y': 1, 'Z': 2}[min_range_axis]
    horiz_axes = [i for i in range(3) if i != vertical_axis]
    return vertical_axis, horiz_axes, min_range_axis


def auto_grid_resolution(floor_points):
    """Compute grid resolution from floor point density."""
    sample_n = min(5000, len(floor_points))
    sample_idx = np.random.choice(len(floor_points), sample_n, replace=False)
    density_tree = KDTree(floor_points[sample_idx])
    nn_dists, _ = density_tree.query(floor_points[sample_idx], k=2)
    grid_res = np.median(nn_dists[:, 1])
    return np.clip(grid_res, 0.005, 0.10)



def augment_wall_barrier_from_rest(rest_points, wall_grid, floor_height,
                                   height_range, vertical_axis, horiz_axes,
                                   origin, grid_res, rows, cols,
                                   min_height_coverage=0.6,
                                   min_points_per_cell=3):
    """
    Detect wall-like columns in remaining points and add them to wall barrier.

    remaining points that RANSAC didn't classify may still contain wall
    fragments.  A grid cell is marked as a wall candidate when the
    REST points at that (x, y) span from the floor zone to the ceiling
    zone — only vertical structures (walls, columns) do this.

    To avoid marking wide furniture as walls, morphological opening
    removes thick blobs, keeping only thin line-like structures.

    Parameters
    ----------
    rest_points : ndarray (N, 3)
    wall_grid : ndarray (rows, cols) bool – existing wall raster
    floor_height : float – median Z of floor points
    height_range : float – floor-to-ceiling distance
    vertical_axis : int – index of the vertical axis (0/1/2)
    horiz_axes : list[int] – the two horizontal axis indices
    origin, grid_res, rows, cols – grid geometry
    min_height_coverage : float – fraction of height_range the points
        must span (default 0.6)
    min_points_per_cell : int – minimum REST points in a cell to
        consider it (default 3)

    Returns
    -------
    ndarray (rows, cols) bool – augmented wall barrier grid
    """
    if len(rest_points) < 100:
        return wall_grid.copy()

    rest_2d = rest_points[:, horiz_axes]
    rest_h = rest_points[:, vertical_axis]

    ci = np.clip(((rest_2d[:, 0] - origin[0]) / grid_res).astype(int),
                 0, cols - 1)
    ri = np.clip(((rest_2d[:, 1] - origin[1]) / grid_res).astype(int),
                 0, rows - 1)
    flat_idx = ri * cols + ci

    ceiling_height = floor_height + height_range
    floor_zone = floor_height + height_range * 0.15
    ceiling_zone = ceiling_height - height_range * 0.15

    n_cells = rows * cols
    h_min_grid = np.full(n_cells, np.inf)
    h_max_grid = np.full(n_cells, -np.inf)
    count_grid = np.zeros(n_cells, dtype=int)

    np.minimum.at(h_min_grid, flat_idx, rest_h)
    np.maximum.at(h_max_grid, flat_idx, rest_h)
    np.add.at(count_grid, flat_idx, 1)

    full_height_mask = (
        (count_grid >= min_points_per_cell) &
        (h_min_grid <= floor_zone) &
        (h_max_grid >= ceiling_zone) &
        ((h_max_grid - h_min_grid) >= height_range * min_height_coverage)
    ).reshape(rows, cols)

    n_full_height = int(np.sum(full_height_mask))
    if n_full_height == 0:
        return wall_grid.copy()

    struct_4c = ndimage.generate_binary_structure(2, 1)
    thick_blobs = ndimage.binary_opening(full_height_mask, struct_4c,
                                         iterations=2)
    thin_walls = full_height_mask & ~thick_blobs

    n_thin = int(np.sum(thin_walls))
    n_thick_removed = n_full_height - n_thin

    # Extension filter: remove thin_walls components that only extend
    # existing walls inward (e.g., shelves/furniture against a wall)
    # rather than filling gaps between wall segments.
    # A gap-fill component has wall cells on opposite sides (left+right
    # or top+bottom); an extension has wall on one side only.
    labeled_thin, n_thin_comps = ndimage.label(thin_walls, structure=struct_4c)
    gap_fill_mask = np.zeros_like(thin_walls)
    n_ext_removed = 0

    for comp_id in range(1, n_thin_comps + 1):
        comp_mask = labeled_thin == comp_id
        dilated = ndimage.binary_dilation(comp_mask, struct_4c, iterations=1)
        adjacent = dilated & ~comp_mask
        adj_wall = adjacent & wall_grid

        if not np.any(adj_wall):
            n_ext_removed += int(np.sum(comp_mask))
            continue  # isolated — no adjacent walls → furniture

        comp_rows, comp_cols = np.where(comp_mask)
        r_center = (comp_rows.min() + comp_rows.max()) / 2
        c_center = (comp_cols.min() + comp_cols.max()) / 2

        wall_r, wall_c = np.where(adj_wall)
        has_above = np.any(wall_r < r_center - 0.5)
        has_below = np.any(wall_r > r_center + 0.5)
        has_left = np.any(wall_c < c_center - 0.5)
        has_right = np.any(wall_c > c_center + 0.5)

        opposite = (has_above and has_below) or (has_left and has_right)
        n_sides = sum([has_above, has_below, has_left, has_right])

        if opposite or n_sides >= 3:
            gap_fill_mask |= comp_mask  # gap fill or surrounded → keep
        else:
            n_ext_removed += int(np.sum(comp_mask))

    thin_walls = gap_fill_mask

    augmented = wall_grid | thin_walls
    n_new = int(np.sum(augmented)) - int(np.sum(wall_grid))

    _ui(f"REST augmentation: +{n_new} wall cells ({n_full_height} full-height, "
        f"{n_thick_removed} thick-blob removed)")

    return augmented


# ═══════════════════════════════════════════════════════════════════════════
#  APPROACH A — Wall-Line Barriers from RANSAC Plane Equations
# ═══════════════════════════════════════════════════════════════════════════

def _load_wall_segments(run_folder, base_name, wall_points, plane_data, config):
    """Load or reconstruct individual wall segments.

    Tries wall_segments.npy first (saved by RANSAC).  Falls back to
    re-clustering wall_points by nearest plane equation.

    Returns list[dict] with 'plane_eq' (4-tuple) and 'points' (N×3 array).
    """
    # Wall segments are an optional RANSAC output — search the new ransac
    # stage dir first and fall back to the flat run folder for legacy.
    from pipeline_paths import stage_dir as _stage_dir
    seg_path = os.path.join(_stage_dir(run_folder, "ransac", create=False),
                            f"{base_name}_wall_segments.npy")
    if not os.path.exists(seg_path):
        seg_path = os.path.join(run_folder, f"{base_name}_wall_segments.npy")
    if os.path.exists(seg_path):
        segments = np.load(seg_path, allow_pickle=True)
        return list(segments)

    wall_planes = plane_data.get('wall_planes', [])
    if not wall_planes:
        return []

    plane_eqs = np.array([list(p[0]) for p in wall_planes])  # (K, 4)
    normals = plane_eqs[:, :3]                                 # (K, 3)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0

    # Signed distance of every point to every plane: |ax+by+cz+d| / ||n||
    # wall_points (N, 3), plane_eqs (K, 4)
    dists = np.abs(wall_points @ normals.T + plane_eqs[:, 3]) / norms.T  # (N, K)

    nearest_plane = np.argmin(dists, axis=1)                   # (N,)
    nearest_dist = dists[np.arange(len(wall_points)), nearest_plane]

    max_dist = config.wall_reassign_max_dist_factor * plane_data.get('threshold', 0.05)

    segments = []
    for k in range(len(wall_planes)):
        mask = (nearest_plane == k) & (nearest_dist < max_dist)
        pts = wall_points[mask]
        if len(pts) >= config.wall_line_min_points:
            segments.append({
                'plane_eq': list(plane_eqs[k]),
                'points': pts,
            })

    return segments


def _fit_2d_line_segments(points_2d, residual_threshold, min_points,
                          min_length_m, max_iterations=200):
    """Iterative 2D RANSAC line fitting using rho-theta parameterization.

    Returns list of ((x1,y1),(x2,y2)) line segment endpoints.
    """
    remaining = points_2d.copy()
    segments = []

    while len(remaining) >= min_points:
        best_inlier_mask = None
        best_count = 0

        n = len(remaining)
        for _ in range(max_iterations):
            # Sample 2 random points
            idx = np.random.choice(n, 2, replace=False)
            p1, p2 = remaining[idx[0]], remaining[idx[1]]
            d = p2 - p1
            length = np.linalg.norm(d)
            if length < 1e-9:
                continue

            # Line normal (perpendicular to direction)
            normal = np.array([-d[1], d[0]]) / length
            # Signed distance of all points to this line
            dists = np.abs((remaining - p1) @ normal)
            inlier_mask = dists < residual_threshold
            count = int(np.sum(inlier_mask))

            if count > best_count:
                best_count = count
                best_inlier_mask = inlier_mask

        if best_count < min_points:
            break

        inliers = remaining[best_inlier_mask]
        remaining = remaining[~best_inlier_mask]

        # Refine direction via PCA on inliers
        centroid = inliers.mean(axis=0)
        centered = inliers - centroid
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        direction = eigvecs[:, -1]  # largest eigenvalue = principal axis

        # Project inliers onto principal axis to find endpoints
        projections = centered @ direction
        t_min, t_max = projections.min(), projections.max()
        seg_length = t_max - t_min

        if seg_length < min_length_m:
            continue

        p_start = centroid + t_min * direction
        p_end = centroid + t_max * direction
        segments.append((tuple(p_start), tuple(p_end)))

    return segments


def _draw_line_segments_on_grid(segments, origin, grid_res, rows, cols):
    """Rasterize line segments as 1-cell-wide barriers using Bresenham.

    Returns bool grid (rows, cols).
    """
    from skimage.draw import line as bresenham_line

    barrier = np.zeros((rows, cols), dtype=bool)

    for (x1, y1), (x2, y2) in segments:
        # World → grid coordinates
        c1 = int(round((x1 - origin[0]) / grid_res))
        r1 = int(round((y1 - origin[1]) / grid_res))
        c2 = int(round((x2 - origin[0]) / grid_res))
        r2 = int(round((y2 - origin[1]) / grid_res))

        # Clip to grid bounds
        c1 = np.clip(c1, 0, cols - 1)
        r1 = np.clip(r1, 0, rows - 1)
        c2 = np.clip(c2, 0, cols - 1)
        r2 = np.clip(r2, 0, rows - 1)

        rr, cc = bresenham_line(r1, c1, r2, c2)
        barrier[rr, cc] = True

    return barrier


def _detect_and_close_wall_gaps(segments, config):
    """Detect gaps between co-linear wall segment endpoints.

    Returns:
        closing_segments: list of segments to draw (artifact gaps < close_max)
        doorways: list of (midpoint, gap_width) for identified doorways
    """
    closing_segments = []
    doorways = []

    if len(segments) < 2:
        return closing_segments, doorways

    # Precompute direction vectors for each segment
    seg_info = []
    for (x1, y1), (x2, y2) in segments:
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx * dx + dy * dy)
        if length < 1e-9:
            continue
        direction = np.array([dx, dy]) / length
        midpoint = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        endpoints = [np.array([x1, y1]), np.array([x2, y2])]
        seg_info.append({
            'direction': direction,
            'midpoint': midpoint,
            'endpoints': endpoints,
            'length': length,
        })

    angle_threshold_rad = np.radians(15)
    perp_dist_max = config.wall_line_ransac_residual_m * 5  # ~0.15 m

    for i in range(len(seg_info)):
        for j in range(i + 1, len(seg_info)):
            si, sj = seg_info[i], seg_info[j]

            # Check co-linearity: angle between directions
            dot = abs(np.dot(si['direction'], sj['direction']))
            dot = min(dot, 1.0)
            angle = np.arccos(dot)
            if angle > angle_threshold_rad:
                continue

            # Check perpendicular distance between the two lines
            # Use segment i's normal to measure distance to segment j's midpoint
            normal_i = np.array([-si['direction'][1], si['direction'][0]])
            perp_dist = abs(np.dot(sj['midpoint'] - si['midpoint'], normal_i))
            if perp_dist > perp_dist_max:
                continue

            # Find the two nearest endpoints (one from each segment)
            min_gap = np.inf
            best_pair = None
            for ei in si['endpoints']:
                for ej in sj['endpoints']:
                    gap = np.linalg.norm(ei - ej)
                    if gap < min_gap:
                        min_gap = gap
                        best_pair = (ei, ej)

            if best_pair is None:
                continue

            gap_mid = (best_pair[0] + best_pair[1]) / 2

            if min_gap < config.wall_gap_close_max_m:
                # Scan artifact — close the gap
                closing_segments.append(
                    (tuple(best_pair[0]), tuple(best_pair[1]))
                )
            elif (config.wall_gap_doorway_min_m <= min_gap
                  <= config.wall_gap_doorway_max_m):
                # Doorway — record but leave open
                doorways.append((tuple(gap_mid), min_gap))

    return closing_segments, doorways


def _build_wall_line_barrier(wall_points, plane_data, horiz_axes,
                             origin, grid_res, rows, cols,
                             run_folder, base_name, config):
    """Build wall barrier grid from RANSAC plane equations + wall points.

    Replaces morphological closing with precise 1-cell-wide line barriers.

    Returns (wall_barrier, doorways).
    """
    # 1. Load or reconstruct per-plane wall segments
    segments_data = _load_wall_segments(
        run_folder, base_name, wall_points, plane_data, config
    )

    if not segments_data:
        wall_2d = wall_points[:, horiz_axes]
        barrier = points_to_grid(wall_2d, origin, grid_res, rows, cols)
        return barrier, []

    # 2. For each segment cluster: project to 2D, fit line segments
    all_line_segments = []
    for seg in segments_data:
        pts_3d = seg['points']
        if len(pts_3d) < config.wall_line_min_points:
            continue

        # Project to 2D using horizontal axes
        pts_2d = pts_3d[:, horiz_axes]

        line_segs = _fit_2d_line_segments(
            pts_2d,
            residual_threshold=config.wall_line_ransac_residual_m,
            min_points=config.wall_line_min_points,
            min_length_m=config.wall_line_min_length_m,
        )
        all_line_segments.extend(line_segs)

    # 3. Detect and close gaps
    closing_segs, doorways = _detect_and_close_wall_gaps(
        all_line_segments, config
    )

    # 4. Combine original + closing segments and rasterize
    all_segs_to_draw = all_line_segments + closing_segs
    wall_barrier = _draw_line_segments_on_grid(
        all_segs_to_draw, origin, grid_res, rows, cols
    )

    # 5. At coarse resolutions (>50mm), dilate by 1 to ensure connectivity
    if grid_res > 0.05:
        struct_4conn = ndimage.generate_binary_structure(2, 1)
        wall_barrier = ndimage.binary_dilation(wall_barrier, struct_4conn,
                                                iterations=1)

    return wall_barrier, doorways


def _load_inputs(run_folder, base_name):
    """Load floor, walls point clouds and RANSAC metadata.

    Floor loading priority:
      1. structural_filled.ply (gap-filled from clustering) — extract floor-height slice
      2. floor.ply (raw RANSAC output) — fallback
    Ceiling is no longer loaded; the pipeline focuses on walkable floor area.
    """
    # Layout-aware: read RANSAC outputs from <run>/stages/ransac/ and
    # clustering outputs from <run>/stages/clustering/. Falls back to flat
    # ``run_folder`` automatically for legacy run folders.
    from pipeline_paths import stage_dir
    ransac_dir = stage_dir(run_folder, "ransac", create=False)
    cluster_dir = stage_dir(run_folder, "clustering", create=False)

    raw_floor_pcd = load_point_cloud(os.path.join(ransac_dir, f"{base_name}_floor.ply"))
    walls_pcd = load_point_cloud(os.path.join(cluster_dir, f"{base_name}_walls_cleaned.ply"))

    plane_data = np.load(
        os.path.join(ransac_dir, f"{base_name}_plane_models.npy"),
        allow_pickle=True
    ).item()

    filled_path = os.path.join(cluster_dir, f"{base_name}_structural_filled.ply")
    raw_floor_pts = np.asarray(raw_floor_pcd.points)
    vertical_axis_idx = None
    ranges = {i: raw_floor_pts[:, i].max() - raw_floor_pts[:, i].min() for i in range(3)}
    vertical_axis_idx = min(ranges, key=ranges.get)

    if os.path.exists(filled_path):
        filled_pcd = o3d.io.read_point_cloud(filled_path)
        filled_pts = np.asarray(filled_pcd.points)

        floor_h_median = np.median(raw_floor_pts[:, vertical_axis_idx])
        floor_h_tolerance = plane_data['threshold'] * 4

        floor_height_mask = (
            np.abs(filled_pts[:, vertical_axis_idx] - floor_h_median) < floor_h_tolerance
        )

        if filled_pcd.has_colors():
            colors = np.asarray(filled_pcd.colors)
            green_mask = (colors[:, 1] > 0.5) & (colors[:, 0] < 0.5) & (colors[:, 2] < 0.5)
            floor_from_filled = filled_pts[floor_height_mask & green_mask]
        else:
            floor_from_filled = filled_pts[floor_height_mask]

        if len(floor_from_filled) > 0:
            enhanced_pts = np.vstack([raw_floor_pts, floor_from_filled])
            floor_pcd = o3d.geometry.PointCloud()
            floor_pcd.points = o3d.utility.Vector3dVector(enhanced_pts)
            pass  # floor enhancement detail goes to log
        else:
            floor_pcd = raw_floor_pcd
    else:
        floor_pcd = raw_floor_pcd

    return floor_pcd, walls_pcd, plane_data


def _load_world_offset(run_folder):
    """Locate and load the preprocessing centering offset sidecar.

    Preprocessing writes ``<base>_world_offset.npy`` next to the preprocessed
    .ply (in the run's ``stages/preprocessing/`` dir). Re-adding this vector to
    grid coordinates emits them in the raw scan's native frame instead of the
    centered frame, so the backend no longer has to nudge shapes manually.

    The preprocessing dir lives at the *run* level, not per-storey, so we probe
    both the storey-local layout (single-storey) and the parent (multi-storey),
    plus the legacy flat layout. Returns a length-3 ``np.ndarray`` (zeros when
    no sidecar is found — e.g. legacy runs predating this feature).
    """
    candidates = [
        os.path.join(run_folder, "stages", "preprocessing"),                  # single-storey new
        os.path.join(os.path.dirname(run_folder), "stages", "preprocessing"), # multi-storey new
        run_folder,                                                           # legacy flat
        os.path.dirname(run_folder),
    ]
    for d in candidates:
        hits = glob.glob(os.path.join(d, "*_world_offset.npy"))
        if hits:
            try:
                offset = np.asarray(np.load(hits[0]), dtype=float).reshape(3)
                print(f"  World offset loaded: {os.path.basename(hits[0])} "
                      f"= [{offset[0]:.3f}, {offset[1]:.3f}, {offset[2]:.3f}]")
                return offset
            except Exception as e:
                print(f"  WARNING: failed to read {hits[0]}: {e}")
                break
    print("  World offset sidecar not found — emitting centered coordinates "
          "(world_offset = 0).")
    return np.zeros(3)


def _build_structural_envelope(floor_points, wall_points, horiz_axes):
    """
    Build the structural point set from floor + walls only (no ceiling).
    Returns (structural_2d, floor_2d, wall_2d).
    """
    structural_all = np.vstack([floor_points, wall_points])
    structural_2d = structural_all[:, horiz_axes]
    floor_2d = floor_points[:, horiz_axes]
    wall_2d = wall_points[:, horiz_axes]

    return structural_2d, floor_2d, wall_2d


def _build_grids(structural_2d, floor_2d, wall_2d, grid_res, config):
    """
    Build 2D occupancy grids: envelope, floor, wall barrier.
    Returns (envelope_filled, floor_grid, wall_barrier, grid_shape_info).
    """
    pad = grid_res * 5
    origin = structural_2d.min(axis=0) - pad
    extent = structural_2d.max(axis=0) + pad
    grid_cols = int(np.ceil((extent[0] - origin[0]) / grid_res)) + 1
    grid_rows = int(np.ceil((extent[1] - origin[1]) / grid_res)) + 1

    struct_8conn = ndimage.generate_binary_structure(2, 2)
    struct_4conn = ndimage.generate_binary_structure(2, 1)

    # Envelope
    envelope_grid = points_to_grid(structural_2d, origin, grid_res, grid_rows, grid_cols)
    envelope_closed = ndimage.binary_closing(
        envelope_grid, struct_8conn, iterations=config.envelope_closing_iters
    )
    envelope_filled = ndimage.binary_fill_holes(envelope_closed)

    # Floor
    floor_grid = points_to_grid(floor_2d, origin, grid_res, grid_rows, grid_cols)

    # Wall barrier
    wall_grid = points_to_grid(wall_2d, origin, grid_res, grid_rows, grid_cols)
    wall_closed = ndimage.binary_closing(wall_grid, struct_4conn,
                                         iterations=config.wall_closing_iters)
    if config.wall_erosion_iters > 0:
        wall_barrier = ndimage.binary_erosion(
            wall_closed, struct_4conn, iterations=config.wall_erosion_iters
        )
        wall_barrier = wall_barrier | wall_grid
    else:
        wall_barrier = wall_closed

    grid_info = {
        'origin': origin,
        'extent': extent,
        'rows': grid_rows,
        'cols': grid_cols,
        'pad': pad,
        'struct_4conn': struct_4conn,
        'struct_8conn': struct_8conn,
    }

    return envelope_filled, floor_grid, wall_barrier, grid_info


def _remove_floating_wall_fragments(wall_barrier, grid_info, grid_res, config):
    """
    Remove wall-barrier connected components that are both short and isolated.
    Real walls are either long (metres) or connected to other walls at corners.
    Short stubs floating alone inside a room come from furniture mis-classified
    as walls or from REST-augmentation noise — they create false room splits.
    """
    if not config.wall_floating_removal_enabled:
        return wall_barrier

    struct_8conn = grid_info['struct_8conn']
    wall_labels, n_walls = ndimage.label(wall_barrier, structure=struct_8conn)
    if n_walls == 0:
        return wall_barrier

    min_length_cells   = config.wall_min_real_length_m / grid_res
    connection_radius  = max(2, int(config.wall_min_connection_radius_m / grid_res))

    removed = np.zeros_like(wall_barrier)
    n_removed = 0
    n_removed_cells = 0

    for wid in range(1, n_walls + 1):
        wall_comp = (wall_labels == wid)

        rr, cc = np.where(wall_comp)
        length_cells = max(rr.max() - rr.min(), cc.max() - cc.min()) + 1
        if length_cells >= min_length_cells:
            continue   # long enough to be real

        dilated = ndimage.binary_dilation(
            wall_comp, struct_8conn, iterations=connection_radius
        )
        if np.any(dilated & wall_barrier & ~wall_comp):
            continue   # connected to another wall → keep

        removed |= wall_comp
        n_removed += 1
        n_removed_cells += int(np.sum(wall_comp))

    return wall_barrier & ~removed


def _ray_dist_to_wall(r0, c0, dr, dc, wall_barrier, max_cells):
    """Steps from (r0,c0) in direction (dr,dc) until hitting a wall or max_cells."""
    rows, cols = wall_barrier.shape
    r, c = r0, c0
    for step in range(1, max_cells + 1):
        r = int(round(r0 + dr * step))
        c = int(round(c0 + dc * step))
        if r < 0 or r >= rows or c < 0 or c >= cols:
            return max_cells
        if wall_barrier[r, c]:
            return step
    return max_cells


def _seal_doorway_gaps(wall_barrier, grid_res, config):
    """
    Find wall segment endpoint pairs that face each other across a doorway-size
    gap and draw a 1-cell-wide barrier between them.

    This runs BEFORE flood-fill so rooms are never merged through doorways.
    It eliminates the need for post-hoc Voronoi/bottleneck splitting for the
    common case where RANSAC walls have small gaps at doorway positions.

    A wall endpoint is a wall cell with exactly 1 wall neighbor (4-conn).
    Two endpoints "face each other" when each one's wall direction is
    approximately anti-parallel to the gap direction between them.
    """
    from scipy.spatial import cKDTree

    if not config.doorway_seal_enabled:
        _ui("Doorway seal: disabled")
        return np.zeros_like(wall_barrier)

    # ── Find wall endpoints ──
    rows, cols = wall_barrier.shape
    neighbor_count = np.zeros((rows, cols), dtype=np.int8)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.zeros_like(wall_barrier)
        if dr == -1:   shifted[:-1, :] = wall_barrier[1:, :]
        elif dr == 1:  shifted[1:, :]  = wall_barrier[:-1, :]
        elif dc == -1: shifted[:, :-1] = wall_barrier[:, 1:]
        elif dc == 1:  shifted[:, 1:]  = wall_barrier[:, :-1]
        neighbor_count += shifted.astype(np.int8)
    neighbor_count[~wall_barrier] = 0

    endpoint_mask = wall_barrier & (neighbor_count == 1)
    ep_rows, ep_cols = np.where(endpoint_mask)
    if len(ep_rows) < 2:
        _ui(f"Doorway seal: {len(ep_rows)} endpoints (need ≥2) — nothing to seal")
        return np.zeros_like(wall_barrier)

    ep_coords = np.column_stack([ep_rows, ep_cols]).astype(float)

    # Direction from each endpoint toward its single wall neighbor
    ep_dirs = np.zeros((len(ep_rows), 2), dtype=float)
    for idx, (r, c) in enumerate(zip(ep_rows, ep_cols)):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and wall_barrier[nr, nc]:
                ep_dirs[idx] = (dr, dc)
                break

    min_gap = config.doorway_seal_min_m / grid_res
    max_gap = config.doorway_seal_max_m / grid_res
    cos_thresh = config.doorway_seal_cos_thresh

    tree   = cKDTree(ep_coords)
    pairs  = tree.query_pairs(max_gap, output_type='ndarray')

    doorway_barrier = np.zeros((rows, cols), dtype=bool)
    n_sealed = 0
    n_rej_too_close   = 0   # gap < min_gap
    n_rej_not_facing  = 0   # endpoint dirs not anti-parallel to gap
    n_rej_thin_strip  = 0   # perp ray hit wall < min_room_depth on one side
    n_rej_open_space  = 0   # perp ray exceeded max_room_depth on one side

    for i, j in pairs:
        dr = ep_coords[j, 0] - ep_coords[i, 0]
        dc = ep_coords[j, 1] - ep_coords[i, 1]
        dist = np.sqrt(dr * dr + dc * dc)
        if dist < min_gap:
            n_rej_too_close += 1
            continue

        gap_dir = np.array([dr, dc]) / dist
        dot_i = float(ep_dirs[i] @ gap_dir)   # should be < 0 (wall goes away from j)
        dot_j = float(ep_dirs[j] @ gap_dir)   # should be > 0 (wall goes away from i)

        if not (dot_i < -cos_thresh and dot_j > cos_thresh):
            n_rej_not_facing += 1
            continue

        # ── Perpendicular room-depth check ──
        # Cast rays from the gap midpoint in both directions PERPENDICULAR to the
        # seal (i.e. into the two rooms on each side).  Both must find a wall
        # within [min_room_depth, max_room_depth]:
        #   • Too close  → the seal would create a thin strip (false seal)
        #   • Too far    → one side is an open corridor/hallway (false seal)
        mid_r = (ep_coords[i, 0] + ep_coords[j, 0]) / 2.0
        mid_c = (ep_coords[i, 1] + ep_coords[j, 1]) / 2.0
        # Perpendicular directions (90° rotation of gap_dir)
        perp_dr_a, perp_dc_a = -gap_dir[1],  gap_dir[0]
        perp_dr_b, perp_dc_b =  gap_dir[1], -gap_dir[0]

        min_depth = config.doorway_seal_min_room_depth_m / grid_res
        max_depth = config.doorway_seal_max_room_depth_m / grid_res
        max_search = int(max_depth) + 1

        d_a = _ray_dist_to_wall(int(round(mid_r)), int(round(mid_c)),
                                perp_dr_a, perp_dc_a, wall_barrier, max_search)
        d_b = _ray_dist_to_wall(int(round(mid_r)), int(round(mid_c)),
                                perp_dr_b, perp_dc_b, wall_barrier, max_search)

        if d_a < min_depth or d_b < min_depth:
            n_rej_thin_strip += 1
            continue   # would create a thin strip on one side
        if d_a > max_depth or d_b > max_depth:
            n_rej_open_space += 1
            continue   # one side is open space (corridor/hallway)

        # Draw barrier line from endpoint i to endpoint j
        r1, c1 = int(round(ep_coords[i, 0])), int(round(ep_coords[i, 1]))
        r2, c2 = int(round(ep_coords[j, 0])), int(round(ep_coords[j, 1]))
        n_steps = max(abs(r2 - r1), abs(c2 - c1), 1)
        for step in range(n_steps + 1):
            t  = step / n_steps
            rr = int(round(r1 + t * (r2 - r1)))
            cc = int(round(c1 + t * (c2 - c1)))
            if 0 <= rr < rows and 0 <= cc < cols:
                doorway_barrier[rr, cc] = True
        n_sealed += 1

    _ui(
        f"Doorway seal: {len(ep_rows)} endpoints, {len(pairs)} candidate pairs "
        f"(gap ≤ {config.doorway_seal_max_m:.2f} m), {n_sealed} sealed"
    )
    _ui(
        f"  Rejections — too_close:{n_rej_too_close} "
        f"not_facing:{n_rej_not_facing} "
        f"thin_strip:{n_rej_thin_strip} "
        f"open_space:{n_rej_open_space}"
    )
    return doorway_barrier


def _compute_apartment_interior(envelope_filled, floor_grid, wall_barrier,
                                grid_info, config, ceiling_grid=None):
    """
    Flood-fill through envelope minus walls, seeded by floor AND ceiling points.
    Ceiling is used as an additional seed so rooms with furniture-occluded floors
    (bathrooms, storage, cluttered bedrooms) are still reached by the flood-fill.
    Returns (apartment_interior, floor_seed) grids.
    """
    struct_8conn = grid_info['struct_8conn']
    floodable = envelope_filled & ~wall_barrier

    # Seed from floor AND ceiling — ceiling is rarely occluded so it reaches
    # rooms whose floor points were blocked by furniture.
    seed_source = floor_grid.copy()
    n_ceiling_seed = 0
    if ceiling_grid is not None and np.any(ceiling_grid):
        seed_source = seed_source | ceiling_grid
        n_ceiling_seed = int(np.sum(ceiling_grid & ~floor_grid))

    floor_seed = ndimage.binary_dilation(
        seed_source, struct_8conn, iterations=config.floor_seed_dilation
    )
    seed_cells = floor_seed & floodable

    flood_labels, n_flood_components = ndimage.label(floodable, structure=struct_8conn)

    apartment_interior = np.zeros_like(floodable)
    for comp_id in range(1, n_flood_components + 1):
        component_mask = flood_labels == comp_id
        if np.any(component_mask & seed_cells):
            apartment_interior = apartment_interior | component_mask

    return apartment_interior, floor_seed


def _detect_ceiling_gaps(apartment_interior, ceiling_2d, grid_info, config):
    """
    Detect areas with floor but no ceiling (balconies, terraces).
    Returns (ceiling_barrier, ceiling_coverage).
    """
    rows, cols = apartment_interior.shape
    origin = grid_info['origin']
    grid_res_local = (grid_info['extent'][0] - grid_info['origin'][0]) / max(grid_info['cols'] - 1, 1)
    struct_8conn = grid_info['struct_8conn']
    struct_4conn = grid_info['struct_4conn']

    ceiling_barrier = np.zeros((rows, cols), dtype=bool)
    ceiling_coverage = np.zeros((rows, cols), dtype=bool)

    if not config.ceiling_gap_enabled or len(ceiling_2d) < 100:
        return ceiling_barrier, ceiling_coverage

    ceiling_grid = points_to_grid(ceiling_2d, origin, grid_res_local, rows, cols)

    ceiling_coverage = ndimage.binary_dilation(
        ceiling_grid, struct_8conn, iterations=config.ceiling_dilation
    )
    ceiling_coverage = ndimage.binary_closing(ceiling_coverage, struct_8conn, iterations=1)

    no_ceiling_zone = apartment_interior & ~ceiling_coverage
    n_no_ceiling = np.sum(no_ceiling_zone)

    if n_no_ceiling > 10:
        ceiling_zone = apartment_interior & ceiling_coverage
        boundary_ceiling = (
            ndimage.binary_dilation(ceiling_zone, struct_4conn, iterations=1) &
            ndimage.binary_dilation(no_ceiling_zone, struct_4conn, iterations=1)
        )
        ceiling_barrier = boundary_ceiling & apartment_interior
    return ceiling_barrier, ceiling_coverage


def _validate_neck_as_doorway(neck_cells, wall_barrier, grid_res, config):
    """
    Validate that a detected bottleneck neck is a real doorway, not a
    corridor elbow or other non-doorway constriction.

    Two checks:
    1. Physical width — the neck's long dimension (passage width in metres)
       must fall within [bottleneck_min_width_m, bottleneck_max_width_m].
       The Voronoi boundary spans the passage width, so long_dim IS the
       passage width.  The old aspect-ratio check was wrong: a 0.9 m doorway
       at grid_res=0.035 m produces a 26:1 neck that always failed aspect ≤ 6.
    2. Door-frame wall flanking — wall barrier cells must exist on BOTH sides
       of the gap along the principal axis (wall direction), within half the
       max doorway width.  L-bend outer-corner walls are further away; L-bend
       inner corners have no wall — both cases are rejected.

    Returns (is_doorway: bool, reason: str).
    """
    neck_coords = np.array(np.where(neck_cells)).T  # (N, 2) row, col
    n_neck = len(neck_coords)

    if n_neck < 2:
        return False, "too_small"

    # ── Neck geometry via PCA ──
    centroid = neck_coords.mean(axis=0)
    centered = neck_coords - centroid

    if n_neck > 2:
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
    else:
        diff = centered[1] - centered[0]
        norm = np.linalg.norm(diff)
        if norm < 1e-10:
            return False, "degenerate"
        principal = diff / norm
        perpendicular = np.array([-principal[1], principal[0]])
        eigenvectors = np.column_stack([perpendicular, principal])

    principal     = eigenvectors[:, -1]  # longest direction of neck = wall direction
    perpendicular = eigenvectors[:, 0]   # shortest direction = room-to-room direction

    proj_p = centered @ principal
    proj_q = centered @ perpendicular
    length_m = (proj_p.max() - proj_p.min()) * grid_res + grid_res
    width_m  = (proj_q.max() - proj_q.min()) * grid_res + grid_res

    long_dim  = max(length_m, width_m)   # passage width in metres
    short_dim = min(length_m, width_m)

    # ── Check 1: physical passage width ──
    # long_dim equals the doorway width because the Voronoi boundary spans
    # the gap.  Corridor sections / L-bend diagonals are wider than max_width.
    if long_dim < config.bottleneck_min_width_m:
        return False, f"passage too narrow ({long_dim:.2f} m < {config.bottleneck_min_width_m:.2f} m)"
    if long_dim > config.bottleneck_max_width_m:
        return False, f"passage too wide ({long_dim:.2f} m > {config.bottleneck_max_width_m:.2f} m)"

    # ── Check 2: door-frame walls within half-gap distance along the principal ──
    # At a real doorway the door-frame walls terminate at ±(gap_width/2) from
    # the neck centroid along the principal axis (≤ 1.0 m for a 2.0 m max gap).
    # For an internal room split the nearest walls are at ±(room_width/2), which
    # is typically much further away.  We use max_principal_m = 1.0 m as the
    # hard limit (not tied to bottleneck_max_width_m) so that widening the max
    # width for RANSAC gap inflation does not also widen this discriminator.
    max_principal_m     = min(config.bottleneck_max_width_m / 2.0, 1.0)
    max_principal_cells = max_principal_m / grid_res
    dilation_cells      = int(max_principal_cells) + 2
    struct = ndimage.generate_binary_structure(2, 1)
    neck_dilated = ndimage.binary_dilation(neck_cells, struct, iterations=dilation_cells)
    nearby_wall_coords = np.array(np.where(neck_dilated & wall_barrier & ~neck_cells)).T

    if len(nearby_wall_coords) < 2:
        return False, "no nearby walls"

    proj_principal = (nearby_wall_coords - centroid) @ principal
    near_pos = np.any((proj_principal >  1) & (proj_principal <=  max_principal_cells))
    near_neg = np.any((proj_principal < -1) & (proj_principal >= -max_principal_cells))

    if near_pos and near_neg:
        return True, f"doorway (door-frame walls within {max_principal_m:.2f} m, width={long_dim:.2f} m)"

    return False, f"door-frame walls not within {max_principal_m:.2f} m on both sides"


def _detect_bottlenecks(room_labels, n_regions, apartment_interior,
                        combined_barrier, wall_barrier, grid_res,
                        grid_info, config):
    """
    Detect doorway bottlenecks via progressive erosion with doorway
    validation (wall-flanking + aspect ratio checks).
    Returns (updated room_labels, updated n_regions, bottleneck_barrier,
             updated combined_barrier).
    """
    rows, cols = apartment_interior.shape
    struct_4conn = grid_info['struct_4conn']

    if config.connectivity == 4:
        label_structure = ndimage.generate_binary_structure(2, 1)
    else:
        label_structure = ndimage.generate_binary_structure(2, 2)

    bottleneck_barrier = np.zeros((rows, cols), dtype=bool)

    if not config.bottleneck_enabled:
        return room_labels, n_regions, bottleneck_barrier, combined_barrier

    min_erosion = max(1, round(config.bottleneck_min_width_m / (2 * grid_res)))
    max_erosion = max(min_erosion + 1, round(config.bottleneck_max_width_m / (2 * grid_res)))

    min_room_cells = int(config.min_room_area_m2 / (grid_res ** 2))
    min_check_cells = min_room_cells * 3
    n_bottlenecks_found = 0
    n_rejected = 0

    for region_id in range(1, n_regions + 1):
        region_mask = room_labels == region_id
        region_size = np.sum(region_mask)

        if region_size < min_check_cells:
            continue

        region_area_m2 = region_size * grid_res ** 2
        best_split_erosion = None
        best_n_fragments = 1

        for erosion_iter in range(min_erosion, max_erosion + 1):
            eroded = ndimage.binary_erosion(
                region_mask, struct_4conn, iterations=erosion_iter
            )
            if np.sum(eroded) < min_room_cells:
                break

            eroded_labels, n_fragments = ndimage.label(eroded, structure=label_structure)
            valid_fragments = 0
            for frag_id in range(1, n_fragments + 1):
                if np.sum(eroded_labels == frag_id) >= min_room_cells:
                    valid_fragments += 1

            if valid_fragments > best_n_fragments:
                best_n_fragments = valid_fragments
                best_split_erosion = erosion_iter

        if best_split_erosion is not None and best_n_fragments > 1:
            eroded = ndimage.binary_erosion(
                region_mask, struct_4conn, iterations=best_split_erosion
            )
            eroded_labels, n_fragments = ndimage.label(eroded, structure=label_structure)

            # ── Voronoi partition: assign each cell to its nearest eroded fragment ──
            # Replaces dilation-reconstruction which collapses to near-zero cells
            # when multiple fragments dilated back together cover the entire region.
            nearest_label = np.zeros(region_mask.shape, dtype=int)
            min_dist = np.full(region_mask.shape, np.inf)

            valid_frag_ids = []
            for frag_id in range(1, n_fragments + 1):
                frag_mask = eroded_labels == frag_id
                if int(np.sum(frag_mask)) < min_room_cells:
                    continue
                valid_frag_ids.append(frag_id)
                dist = ndimage.distance_transform_edt(~frag_mask)
                closer = (dist < min_dist) & region_mask
                min_dist[closer] = dist[closer]
                nearest_label[closer] = frag_id

            if len(valid_frag_ids) <= 1:
                continue

            # Extract 1-cell-wide boundaries between adjacent Voronoi regions.
            # These are always connected and span each passage — unlike dilated
            # reconstructions which leave gaps when fragments overlap.
            neck_cells = np.zeros_like(region_mask, dtype=bool)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                shifted = np.zeros_like(nearest_label)
                if dy == -1:
                    shifted[:-1, :] = nearest_label[1:, :]
                elif dy == 1:
                    shifted[1:, :] = nearest_label[:-1, :]
                elif dx == -1:
                    shifted[:, :-1] = nearest_label[:, 1:]
                elif dx == 1:
                    shifted[:, 1:] = nearest_label[:, :-1]
                neck_cells |= (
                    (nearest_label != shifted) &
                    (nearest_label > 0) & (shifted > 0) &
                    region_mask
                )

            neck_size = int(np.sum(neck_cells))
            n_valid_frags = len(valid_frag_ids)
            # Voronoi boundaries grow with fragment count; allow up to 30% of region
            max_neck_cells = int(region_size * 0.30)

            if 0 < neck_size <= max_neck_cells:
                frag_areas = [
                    int(np.sum(eroded_labels == fid)) * grid_res ** 2
                    for fid in valid_frag_ids
                ]

                # No closing: the Voronoi boundary is a mathematically complete cut by
                # construction (every 4-connected path from A to B must cross it).
                # binary_closing (dilation + erosion) erodes the thin boundary cells
                # at wall junctions, leaving 1-2 cell gaps that let flood-fill through.
                neck_cells = neck_cells & apartment_interior

                if n_valid_frags == 2:
                    # Single passage: validate shape + wall flanking
                    is_doorway, reason = _validate_neck_as_doorway(
                        neck_cells, wall_barrier, grid_res, config
                    )
                else:
                    # Multi-room partition: extract each pairwise boundary and
                    # validate independently.  The old "any 2 wall cells nearby"
                    # check accepted every boundary including hallway-interior
                    # cuts that have no walls at their gap edges.
                    pair_boundaries = {}
                    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        shifted_nl = np.zeros_like(nearest_label)
                        if dy == -1:   shifted_nl[:-1, :] = nearest_label[1:, :]
                        elif dy == 1:  shifted_nl[1:, :]  = nearest_label[:-1, :]
                        elif dx == -1: shifted_nl[:, :-1] = nearest_label[:, 1:]
                        elif dx == 1:  shifted_nl[:, 1:]  = nearest_label[:, :-1]
                        for a in valid_frag_ids:
                            for b in valid_frag_ids:
                                if a >= b:
                                    continue
                                bnd = (
                                    ((nearest_label == a) & (shifted_nl == b)) |
                                    ((nearest_label == b) & (shifted_nl == a))
                                ) & region_mask & apartment_interior
                                if np.any(bnd):
                                    key = (a, b)
                                    if key not in pair_boundaries:
                                        pair_boundaries[key] = np.zeros_like(region_mask, dtype=bool)
                                    pair_boundaries[key] |= bnd

                    validated_neck = np.zeros_like(region_mask, dtype=bool)
                    n_validated = 0
                    n_rejected_pairs = 0
                    for (a, b), bnd in pair_boundaries.items():
                        if int(np.sum(bnd)) < 2:
                            continue
                        ok, pair_reason = _validate_neck_as_doorway(
                            bnd, wall_barrier, grid_res, config
                        )
                        if ok:
                            validated_neck |= bnd
                            n_validated += 1
                        else:
                            n_rejected_pairs += 1

                    if n_validated > 0:
                        neck_cells = validated_neck
                        is_doorway = True
                        reason = (f"multi-room Voronoi ({n_valid_frags} fragments, "
                                  f"{n_validated} doorways / "
                                  f"{n_rejected_pairs} rejected)")
                    else:
                        is_doorway = False
                        reason = (f"multi-room Voronoi ({n_valid_frags} fragments): "
                                  f"no pairwise boundary passed validation")

                if is_doorway:
                    bottleneck_barrier = bottleneck_barrier | neck_cells
                    n_bottlenecks_found += 1
                else:
                    n_rejected += 1

    if n_bottlenecks_found > 0:
        combined_barrier = combined_barrier | bottleneck_barrier
        walkable_grid = apartment_interior & ~combined_barrier
        room_labels, n_regions = ndimage.label(walkable_grid, structure=label_structure)
        _ui(f"Bottleneck: {n_bottlenecks_found} doorway split(s) → {n_regions} regions")

    return room_labels, n_regions, bottleneck_barrier, combined_barrier


# ═══════════════════════════════════════════════════════════════════════════
#  APPROACH B — Distance Transform + Watershed Room Splitting
# ═══════════════════════════════════════════════════════════════════════════

class _UnionFind:
    """Simple union-find for merging watershed regions."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _build_wall_plane_data(plane_data, config):
    """
    Extract wall plane equations from RANSAC plane_data for the saddle check.

    Returns (plane_eqs, ransac_threshold) or (None, None) if disabled.
    plane_eqs is (K, 4): each row [a, b, c, d] with ax+by+cz+d=0.
    """
    if not config.saddle_wall_check_enabled:
        return None, None

    wall_planes = plane_data.get('wall_planes', [])
    if not wall_planes:
        return None, None

    try:
        eqs = np.array([list(p[0]) for p in wall_planes], dtype=float)  # (K, 4)
    except Exception:
        return None, None

    threshold = float(plane_data.get('threshold', 0.05))
    return eqs, threshold


def _saddle_on_wall_plane(saddle_rs, saddle_cs, plane_eqs, ransac_threshold,
                          floor_height, vertical_axis, horiz_axes,
                          origin, grid_res, config, return_distance=False):
    """
    Return True if any of the supplied boundary cells lies on (or very close
    to) any RANSAC-detected wall plane in 3D.

    A doorway cut into a RANSAC-detected wall has its 2D boundary line bounded
    by door-jamb cells that sit *exactly* on the wall's 3D plane equation.
    The middle of the doorway gap is in mid-air and far from the plane.  So
    when scoring a watershed boundary, sample EVERY cell of that boundary and
    take the minimum distance to any wall plane: a true doorway will have its
    jamb cells score ~0 m, while a genuine corridor / L-bend has all cells in
    free air.

    Accepts arrays or scalars for ``saddle_rs`` / ``saddle_cs``.

    Threshold: 0.8 × RANSAC fitting tolerance (typically ≈ 0.04 m).

    When ``return_distance=True`` returns ``(is_on_plane, min_distance_m)``
    instead of just the bool — used for diagnostic logging.
    """
    if plane_eqs is None or len(plane_eqs) == 0:
        return (False, float('inf')) if return_distance else False

    rs = np.atleast_1d(np.asarray(saddle_rs, dtype=float))
    cs = np.atleast_1d(np.asarray(saddle_cs, dtype=float))
    if rs.size == 0:
        return (False, float('inf')) if return_distance else False

    # Cell centres → 3D world positions at mid-wall height
    h0 = origin[0] + cs * grid_res
    h1 = origin[1] + rs * grid_res
    z  = floor_height + config.saddle_wall_height_min_m + \
        (config.saddle_wall_height_max_m - config.saddle_wall_height_min_m) / 2.0

    pos = np.zeros((rs.size, 3))
    pos[:, horiz_axes[0]] = h0
    pos[:, horiz_axes[1]] = h1
    pos[:, vertical_axis] = z

    # Distance from each cell to each plane: (N_cells, N_planes)
    a, b, c, d = plane_eqs[:, 0], plane_eqs[:, 1], plane_eqs[:, 2], plane_eqs[:, 3]
    norms = np.sqrt(a**2 + b**2 + c**2)
    norms = np.where(norms < 1e-9, 1.0, norms)
    # |a·x + b·y + c·z + d| / ||n||
    dists = np.abs(pos @ plane_eqs[:, :3].T + plane_eqs[:, 3]) / norms

    # Use 0.8× threshold: a true RANSAC-gap doorway has at least one jamb cell
    # exactly ON a wall plane (distance ≈ 0), while incidental proximity to the
    # infinite plane extension of a distant wall gives distances > 1× threshold.
    # Staying below 1× avoids false positives from infinite planes extending
    # through room interiors.
    min_dist = float(np.min(dists))
    is_on_plane = min_dist < 0.8 * ransac_threshold
    return (is_on_plane, min_dist) if return_distance else is_on_plane


def _walls_extend_along_boundary(bcell_arr, wall_barrier, grid_res,
                                 ahead_m=0.50):
    """
    Doorway-vs-corridor-cut discriminator based on wall direction relative
    to boundary direction.

    A real doorway is a *gap in a wall*: the wall's principal axis runs
    PARALLEL to the watershed boundary (the boundary cuts the door opening,
    while the surrounding wall continues outward from each jamb in the same
    direction as the boundary).  Walking N cells outward along the
    boundary's principal axis from a jamb endpoint lands you back inside
    the wall — and that wall continues for many cells (its full LENGTH,
    typically metres).

    A fictional cut across a corridor is the opposite: the corridor walls
    run PERPENDICULAR to the boundary.  Walking outward along the boundary
    direction does cross a corridor wall right next to the endpoint (cell 1
    is wall_barrier in BOTH cases — that's why the naive "any wall ahead"
    test fails), but it crosses through only the wall's THICKNESS (1–4
    cells after morphological closing) and exits into the next room.

    Discriminator: count how many of the cells in the ahead window contain
    wall_barrier.  Doorway → window is *all* wall (wall length ≫ window).
    Corridor cut → only the first 1–4 cells are wall (wall thickness),
    after that the next room.

    Returns True when at BOTH endpoints the fraction of cells in the ahead
    window that are wall_barrier exceeds the corridor wall thickness +
    margin (≥ 60%).  Returns False otherwise (forces the boundary to merge).
    """
    if bcell_arr is None or len(bcell_arr) < 2:
        return False

    pts = bcell_arr.astype(float)
    centroid = pts.mean(axis=0)
    centered = pts - centroid

    if len(pts) >= 3:
        cov = np.cov(centered.T)
        try:
            _eigvals, eigvecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            return False
        principal = eigvecs[:, -1]  # largest eigenvalue → boundary direction
    else:
        diff = pts[1] - pts[0]
        n = float(np.linalg.norm(diff))
        if n < 1e-9:
            return False
        principal = diff / n

    proj = centered @ principal
    a_idx = int(np.argmin(proj))
    b_idx = int(np.argmax(proj))
    endpoint_a = pts[a_idx]
    endpoint_b = pts[b_idx]

    n_ahead = max(4, int(round(ahead_m / grid_res)))
    rows, cols = wall_barrier.shape
    # Require >60% of the ahead window to be wall.  At wall_closing_iters=2
    # the rasterised wall thickness is ~3 cells; with n_ahead=7 cells (0.5 m
    # at 0.07 m grid) a doorway gives ~7/7=100% (wall is many cells long
    # past the jamb), a corridor cut gives ~3/7=43% (only the wall thickness
    # is wall_barrier; cells beyond are inside the next room).
    min_fraction = 0.60

    def _wall_fraction_ahead(endpoint, dr, dc):
        n_wall = 0
        n_seen = 0
        for k in range(1, n_ahead + 1):
            r = int(round(endpoint[0] + dr * k))
            c = int(round(endpoint[1] + dc * k))
            if 0 <= r < rows and 0 <= c < cols:
                n_seen += 1
                if wall_barrier[r, c]:
                    n_wall += 1
        return (n_wall / n_seen) if n_seen else 0.0

    # endpoint_a sits at the negative end of the principal projection,
    # so "outward" from the boundary is along -principal; symmetrically
    # for endpoint_b along +principal.
    frac_a = _wall_fraction_ahead(endpoint_a, -principal[0], -principal[1])
    frac_b = _wall_fraction_ahead(endpoint_b, +principal[0], +principal[1])
    passed = (frac_a >= min_fraction) and (frac_b >= min_fraction)
    return passed, float(min(frac_a, frac_b))


def _split_rooms_watershed(room_labels, n_regions, apartment_interior,
                           combined_barrier, wall_barrier, grid_res,
                           grid_info, config,
                           plane_eqs=None, ransac_threshold=0.05,
                           floor_height=0.0, vertical_axis=2,
                           horiz_axes=(0, 1)):
    """Split rooms using distance-transform watershed with saddle filtering.

    Replaces progressive erosion + Voronoi bottleneck detection.

    Returns (room_labels, n_regions, watershed_barrier, combined_barrier).
    """
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max


    walkable = apartment_interior & ~combined_barrier

    # 1. Distance transform from walls/barriers
    dist = ndimage.distance_transform_edt(walkable).astype(np.float64)
    dist *= grid_res  # convert to metres

    # 2. Find room seeds at local maxima of distance transform
    min_marker_dist_cells = max(3, int(config.watershed_min_marker_dist_m / grid_res))
    # peak_min_depth_m: how far a cell must sit from any wall to qualify as a
    # room marker.  Independent of saddle_max_m (which controls merge decisions
    # AFTER seeding) — using a single knob for both conflates "smallest room
    # we can detect" with "widest passage we still call a doorway".
    peak_threshold_m = config.watershed_peak_min_depth_m

    coords = peak_local_max(
        dist,
        min_distance=min_marker_dist_cells,
        threshold_abs=peak_threshold_m,
        labels=walkable.astype(int),
    )

    _ui(
        f"Watershed peaks: {len(coords)} "
        f"(min_dist {config.watershed_min_marker_dist_m:.2f} m, "
        f"min_depth {peak_threshold_m:.2f} m above wall)"
    )
    if len(coords) <= 1:
        _ui("  → ≤1 peak; no splitting performed")
        watershed_barrier = np.zeros_like(walkable, dtype=bool)
        return room_labels, n_regions, watershed_barrier, combined_barrier

    # 3. Create markers
    markers = np.zeros(dist.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords):
        markers[r, c] = i + 1
    n_markers = len(coords)

    # 4. Watershed segmentation
    ws_labels = watershed(-dist, markers, mask=walkable)

    # 5. Saddle depth filtering — merge regions connected by wide passages
    #    Collect all boundary pairs and their saddle depths
    struct_4conn = ndimage.generate_binary_structure(2, 1)
    boundary_info = []  # (region_a, region_b, max_saddle_dist, boundary_cells)

    # Compute peak depth for each region
    peak_depths = {}
    for label_id in range(1, n_markers + 1):
        region_mask = ws_labels == label_id
        if np.any(region_mask):
            peak_depths[label_id] = np.max(dist[region_mask])

    # Find boundaries between adjacent regions.
    # Store both the max saddle depth and ALL boundary cell positions so the
    # 3D wall check can sample across the full boundary (the extreme cells are
    # closer to door-frame walls than the deepest-saddle centre).
    pair_saddle         = {}   # (a, b) → max saddle depth (m)
    pair_boundary_cells = {}   # (a, b) → list of (row, col) boundary positions

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.roll(np.roll(ws_labels, dy, axis=0), dx, axis=1)
        boundary_mask = (ws_labels != shifted) & (ws_labels > 0) & (shifted > 0)
        if not np.any(boundary_mask):
            continue

        b_rows, b_cols = np.where(boundary_mask)
        labels_here  = ws_labels[boundary_mask]
        labels_there = shifted[boundary_mask]
        dists_here   = dist[boundary_mask]

        for idx_b in range(len(b_rows)):
            lh, lt, d = labels_here[idx_b], labels_there[idx_b], dists_here[idx_b]
            pair = (min(lh, lt), max(lh, lt))
            if pair not in pair_saddle or d > pair_saddle[pair]:
                pair_saddle[pair] = d
            if pair not in pair_boundary_cells:
                pair_boundary_cells[pair] = []
            pair_boundary_cells[pair].append((b_rows[idx_b], b_cols[idx_b]))

    # Sort by saddle depth descending (merge widest passages first)
    sorted_pairs = sorted(pair_saddle.items(), key=lambda x: -x[1])

    # Union-find merge
    uf = _UnionFind(n_markers + 1)  # 0 unused, labels 1..n_markers
    n_merged = 0

    origin = grid_info['origin']
    n_3d_overrides   = 0   # Fix A: wall along boundary → veto a proposed merge
    n_no_wall_merges = 0   # Fix C': no wall along boundary → force a merge
    n_strict_merges  = 0   # Strict policy: no wall evidence → merge
    saddle_plane_distances = []   # diagnostics: every saddle's nearest-plane distance

    no_wall_thresh = config.watershed_no_wall_merge_factor * ransac_threshold
    strict_mode = config.watershed_require_wall_plane_for_split

    # Pre-compute distance from every cell to the nearest wall_barrier cell
    # (in metres).  Used by strict mode to test whether a watershed boundary
    # actually runs along a real wall, instead of just passing near an infinite
    # plane extension.
    if strict_mode and np.any(wall_barrier):
        wall_dist_grid = ndimage.distance_transform_edt(~wall_barrier) * grid_res
        strict_wall_dist_m  = config.watershed_strict_wall_dist_m
        strict_min_fraction = config.watershed_strict_min_fraction
    else:
        wall_dist_grid = None
        strict_mode = False  # nothing to compare against → fall back to legacy

    # ── Per-pair gate diagnostic file (debug aid) ──
    # Always written to the run folder when strict mode is active, so a single
    # re-run produces a complete trace of which boundary failed which gate.
    _gate_log_lines = []
    _gate_log_path = None
    try:
        # Layout-aware: under new layout the trace file lives in
        # ``<run>/stages/region_growing/`` so it doesn't pollute the
        # run-folder root. Filename gets a ``_storey_N`` suffix in
        # multi-storey runs to avoid clobbering between storeys.
        from pipeline_paths import is_new_layout, stage_dir
        rf = (grid_info.get('run_folder', '.') if isinstance(grid_info, dict)
              else '.')
        base_for_log = (grid_info.get('base_name', '')
                        if isinstance(grid_info, dict) else '')
        if rf and rf != '.' and is_new_layout(rf):
            log_dir = stage_dir(rf, "region_growing")
        else:
            log_dir = rf
        if "_storey_" in base_for_log:
            try:
                idx = int(base_for_log.rsplit("_storey_", 1)[1])
                log_name = f"watershed_gate_trace_storey_{idx}.log"
            except ValueError:
                log_name = "watershed_gate_trace.log"
        else:
            log_name = "watershed_gate_trace.log"
        _gate_log_path = os.path.join(log_dir, log_name)
    except Exception:
        _gate_log_path = None
    _gate_log_lines.append(
        f"plane_eqs={'NONE' if plane_eqs is None else len(plane_eqs)}  "
        f"ransac_thresh={ransac_threshold:.4f}  "
        f"saddle_max={config.watershed_saddle_max_m:.3f}  "
        f"strict_min_frac={strict_min_fraction if strict_mode else 'n/a'}  "
        f"strict_wall_dist={strict_wall_dist_m if strict_mode else 'n/a'}  "
        f"wall_ahead={config.watershed_wall_ahead_m:.2f} m  "
        f"force_merge_saddle>{config.watershed_force_merge_saddle_m:.2f} m  "
        f"force_merge_dir<{config.watershed_force_merge_dir_max:.0%}  "
        f"strict_mode={strict_mode}\n"
        f"{'pair':<10} {'sad_2D':>7} {'frac_w':>7} {'g1':>4} {'g2':>4} "
        f"{'sad_xy':<18} {'frac_dir':>9} {'wide':>4}  decision"
    )

    for (a, b), saddle_depth in sorted_pairs:
        peak_a = peak_depths.get(a, 0)
        peak_b = peak_depths.get(b, 0)
        max_peak = max(peak_a, peak_b)

        if max_peak < 1e-9:
            continue

        ratio = saddle_depth / max_peak

        if strict_mode:
            # Strict policy: a watershed boundary is only kept when ALL THREE
            # gates agree it sits at a real doorway, not somewhere mid-corridor.
            # Any single gate failing collapses the boundary (force-merge).
            #
            # Gate 1 (2D wall-mask):  ≥ strict_min_fraction of boundary cells
            #         lie within strict_wall_dist_m of an actual rasterised
            #         wall cell — the boundary "hugs" a wall.
            # Gate 2 (saddle depth):  saddle_depth ≤ watershed_saddle_max_m —
            #         the deepest cell on the boundary still sits within
            #         half-a-doorway-width of some wall.  Catches fictional
            #         cuts across passages wider than ~1.4 m.
            # Gate 3 (wall extends ALONG boundary):  the actual structural
            #         test that distinguishes a 0.9 m doorway from a 0.9 m
            #         corridor cut.  At a doorway, the wall containing the
            #         door runs parallel to the boundary line, so wall_barrier
            #         extends outward from BOTH endpoints along the boundary's
            #         principal axis.  At a corridor cut, the corridor walls
            #         run PERPENDICULAR to the boundary, so wall_barrier does
            #         NOT extend along the boundary direction.
            #         (The earlier 3D-plane-distance form of Gate 3 was
            #         structurally broken: with N infinite plane equations
            #         in mixed orientations, every point in an apartment
            #         sits ~RANSAC-threshold from at least one plane.)
            bcells = pair_boundary_cells.get((a, b), [])
            if not bcells:
                would_merge = True
                # Trace placeholders for empty boundary
                _gate_log_lines.append(
                    f"({a:>2},{b:>2})    {saddle_depth:>6.3f}     -    "
                    f"   X    X (  -  ,  -  )       -      X  merge"
                )
            else:
                bcell_arr = np.asarray(bcells, dtype=int)
                d_to_wall = wall_dist_grid[bcell_arr[:, 0], bcell_arr[:, 1]]
                frac_on_wall = float(np.mean(d_to_wall <= strict_wall_dist_m))

                # Gate 1
                gate_wall_mask = frac_on_wall >= strict_min_fraction
                # Gate 2
                gate_saddle    = saddle_depth <= config.watershed_saddle_max_m
                # Gate 3 — wall direction test (informational only here).
                _gate_wall_dir, dir_frac = _walls_extend_along_boundary(
                    bcell_arr, wall_barrier, grid_res,
                    ahead_m=config.watershed_wall_ahead_m,
                )

                # ── Combined merge decision ──
                # A boundary is force-merged ONLY when there is corroborating
                # evidence from BOTH the geometric saddle AND the wall-
                # direction test:
                #   - saddle_depth > saddle_force_merge_m   (wide passage)
                #   - dir_frac     < dir_force_merge_max    (no wall along
                #                                            boundary axis)
                #
                # Either signal alone is too weak to distinguish a real
                # doorway whose surrounding wall was missed by upstream
                # RANSAC from a fictional corridor cut: their point-distance
                # geometry is identical when the corridor and doorway are
                # both 0.6–1.4 m wide.  Only when both signals agree is the
                # boundary clearly mid-open-space rather than at a tight
                # constriction.  Tight constrictions (small saddle) are
                # protected as likely real doorways even if upstream walls
                # were not detected — better to leave a hallway slightly
                # over-split than to swallow a small bedroom into the
                # hallway region.
                gates_pass = gate_wall_mask and gate_saddle  # original strict
                wide_open  = (saddle_depth > config.watershed_force_merge_saddle_m
                              and dir_frac  < config.watershed_force_merge_dir_max)
                would_merge = (not gates_pass) or wide_open

                # Diagnostic only: keep the saddle-cell plane distance in the
                # trace log so we can spot if Gate 3 misclassifies anything.
                saddle_plane_dist = float('nan')
                sx_world = sy_world = float('nan')
                bcell_dists_2d = dist[bcell_arr[:, 0], bcell_arr[:, 1]]
                deepest = int(np.argmax(bcell_dists_2d))
                sr, sc = float(bcell_arr[deepest, 0]), float(bcell_arr[deepest, 1])
                sx_world = origin[0] + (sc + 0.5) * grid_res
                sy_world = origin[1] + (sr + 0.5) * grid_res
                if (config.saddle_wall_check_enabled and plane_eqs is not None):
                    _is_on_plane, saddle_plane_dist = _saddle_on_wall_plane(
                        np.array([sr]), np.array([sc]),
                        plane_eqs, ransac_threshold,
                        floor_height, vertical_axis, horiz_axes,
                        origin, grid_res, config, return_distance=True,
                    )
                saddle_plane_distances.append(
                    saddle_plane_dist if saddle_plane_dist == saddle_plane_dist
                    else float(np.min(d_to_wall))
                )

                if would_merge:
                    n_strict_merges += 1

                # Trace line — shows all three signals plus the combined
                # decision.  'wide' marks the force-merge condition.
                _gate_log_lines.append(
                    f"({a:>2},{b:>2})    {saddle_depth:>6.3f}  {frac_on_wall:>6.2f}  "
                    f"{'OK' if gate_wall_mask else 'X':>4} "
                    f"{'OK' if gate_saddle else 'X':>4} "
                    f"({sx_world:>5.2f},{sy_world:>5.2f})  "
                    f"{dir_frac:>8.2f}  "
                    f"{'wide' if wide_open else '   -':>4}  "
                    f"{'merge' if would_merge else 'KEEP'}  "
                    f"plane_d={saddle_plane_dist:.3f}"
                )
        else:
            # Geometric decision: deep saddle or high ratio → merge (open connection)
            would_merge = (saddle_depth > config.watershed_saddle_max_m
                           or ratio > config.watershed_saddle_ratio)

            # 3D wall-plane analysis on the full boundary.  Used symmetrically:
            #   • Fix A   : if a wall plane lies along the boundary, the two
            #               regions ARE separated by a real wall → never merge.
            #   • Fix C'  : if NO wall plane lies anywhere along the boundary,
            #               the boundary is fictional (watershed Voronoi-cut
            #               through open space) → force-merge regardless of
            #               the saddle decision.
            if config.saddle_wall_check_enabled and plane_eqs is not None:
                bcells = pair_boundary_cells.get((a, b), [])
                if bcells:
                    bcell_arr = np.asarray(bcells, dtype=float)
                    is_on_plane, saddle_dist = _saddle_on_wall_plane(
                        bcell_arr[:, 0], bcell_arr[:, 1],
                        plane_eqs, ransac_threshold,
                        floor_height, vertical_axis, horiz_axes,
                        origin, grid_res, config, return_distance=True
                    )
                    saddle_plane_distances.append(saddle_dist)

                    # Fix A: wall present → veto an in-flight merge
                    if would_merge and is_on_plane:
                        would_merge = False
                        n_3d_overrides += 1

                    # Fix C': no wall anywhere → force a merge
                    if not would_merge and saddle_dist > no_wall_thresh:
                        would_merge = True
                        n_no_wall_merges += 1

        if would_merge:
            uf.union(a, b)
            n_merged += 1

    # Flush per-pair gate trace to disk (debug aid)
    if _gate_log_path and _gate_log_lines:
        try:
            with open(_gate_log_path, 'w') as fh:
                fh.write('\n'.join(_gate_log_lines) + '\n')
        except OSError:
            pass

    # Remap labels through union-find
    label_map = {}
    next_label = 1
    for label_id in range(1, n_markers + 1):
        root = uf.find(label_id)
        if root not in label_map:
            label_map[root] = next_label
            next_label += 1

    final_labels = np.zeros_like(ws_labels, dtype=np.int32)
    for label_id in range(1, n_markers + 1):
        root = uf.find(label_id)
        final_labels[ws_labels == label_id] = label_map[root]

    n_final = next_label - 1

    # 6. Filter tiny regions — merge into largest neighbor
    min_room_cells = config.watershed_min_room_area_m2 / (grid_res ** 2)
    for label_id in range(1, n_final + 1):
        region_mask = final_labels == label_id
        area_cells = int(np.sum(region_mask))
        if area_cells < min_room_cells and area_cells > 0:
            # Find the largest neighboring region
            dilated = ndimage.binary_dilation(region_mask, struct_4conn, iterations=1)
            neighbor_zone = dilated & ~region_mask & (final_labels > 0)
            if np.any(neighbor_zone):
                neighbor_labels = final_labels[neighbor_zone]
                # Find most common neighbor
                unique, counts = np.unique(neighbor_labels, return_counts=True)
                merge_into = unique[np.argmax(counts)]
                final_labels[region_mask] = merge_into

    # Relabel contiguously
    unique_labels = np.unique(final_labels[final_labels > 0])
    relabel_map = {old: new for new, old in enumerate(unique_labels, 1)}
    relabeled = np.zeros_like(final_labels)
    for old, new in relabel_map.items():
        relabeled[final_labels == old] = new
    final_labels = relabeled
    n_final = len(unique_labels)

    # 7. Extract watershed boundaries
    watershed_barrier = np.zeros_like(walkable, dtype=bool)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.roll(np.roll(final_labels, dy, axis=0), dx, axis=1)
        watershed_barrier |= (
            (final_labels != shifted)
            & (final_labels > 0) & (shifted > 0)
            & walkable
        )

    combined_barrier = combined_barrier | watershed_barrier
    if strict_mode:
        _ui(
            f"Watershed merges (strict, combined evidence: "
            f"merge if (frac_w<{strict_min_fraction:.0%} OR "
            f"saddle>{config.watershed_saddle_max_m:.2f} m) "
            f"OR (saddle>{config.watershed_force_merge_saddle_m:.2f} m AND "
            f"dir_frac<{config.watershed_force_merge_dir_max:.0%})): "
            f"{len(sorted_pairs)} pairs evaluated, {n_merged} merged"
        )
    else:
        _ui(
            f"Watershed merges: {len(sorted_pairs)} adjacent pairs evaluated, "
            f"{n_merged} merged "
            f"(saddle_max {config.watershed_saddle_max_m:.2f} m, "
            f"ratio_max {config.watershed_saddle_ratio:.2f}); "
            f"3D wall veto fired {n_3d_overrides} times, "
            f"no-wall force-merge fired {n_no_wall_merges} times"
        )
    if saddle_plane_distances:
        spd = np.array(saddle_plane_distances)
        veto_thresh = 0.8 * ransac_threshold
        _ui(
            f"  Saddle-to-nearest-wall-plane distance over {len(spd)} pairs: "
            f"min={spd.min():.3f} m  median={np.median(spd):.3f} m  "
            f"max={spd.max():.3f} m  "
            f"(veto < {veto_thresh:.3f} m, force-merge > {no_wall_thresh:.3f} m)"
        )
    _ui(f"Watershed: {n_final} rooms found")
    return final_labels, n_final, watershed_barrier, combined_barrier


def _split_oversized_rooms(room_labels, n_regions, apartment_interior,
                           combined_barrier, wall_barrier, grid_res,
                           grid_info, config):
    """
    Split rooms larger than ``config.oversized_room_m2`` using Voronoi
    partitioning of erosion fragments (single pass).

    Standard bottleneck detection finds fragments via erosion but fails
    when there are no physical constrictions (missing walls) — the
    dilation-based neck detection produces no barrier because dilated
    fragments overlap.  Voronoi partitioning assigns each cell to its
    *nearest* fragment, and the inter-fragment boundaries become room
    walls, even when the original wall points are absent.
    """
    from scipy.ndimage import distance_transform_edt

    struct_4conn = grid_info['struct_4conn']
    if config.connectivity == 4:
        label_structure = ndimage.generate_binary_structure(2, 1)
    else:
        label_structure = ndimage.generate_binary_structure(2, 2)

    oversized_cells = int(config.oversized_room_m2 / (grid_res ** 2))
    min_room_cells = int(config.min_room_area_m2 / (grid_res ** 2))

    voronoi_barrier = np.zeros_like(apartment_interior, dtype=bool)
    splits = 0

    if not config.voronoi_enabled:
        return room_labels, n_regions, voronoi_barrier, combined_barrier

    for region_id in range(1, n_regions + 1):
        region_mask = room_labels == region_id
        region_size = int(np.sum(region_mask))

        if region_size < oversized_cells:
            continue

        region_area_m2 = region_size * grid_res ** 2

        # ── Find erosion that maximises valid fragment count ──
        best_erosion = None
        best_n_valid = 1

        for erosion_iter in range(2, config.voronoi_max_erosion + 1):
            eroded = ndimage.binary_erosion(
                region_mask, struct_4conn, iterations=erosion_iter
            )
            remaining = int(np.sum(eroded))
            if remaining < min_room_cells:
                break

            elabels, n_frags = ndimage.label(
                eroded, structure=label_structure
            )
            frag_sizes = []
            for fid in range(1, n_frags + 1):
                fs = int(np.sum(elabels == fid))
                if fs >= min_room_cells:
                    frag_sizes.append(fs)

            n_valid = len(frag_sizes)
            if n_valid <= 1:
                continue

            if n_valid > best_n_valid:
                best_n_valid = n_valid
                best_erosion = erosion_iter

        if best_erosion is None or best_n_valid <= 1:
            continue

        # ── Re-erode at best level ──
        eroded = ndimage.binary_erosion(
            region_mask, struct_4conn, iterations=best_erosion
        )
        eroded_labels, n_frags = ndimage.label(
            eroded, structure=label_structure
        )

        # ── Voronoi partition: each cell → nearest valid fragment ──
        nearest_label = np.zeros(region_mask.shape, dtype=int)
        min_dist = np.full(region_mask.shape, np.inf)

        valid_frag_ids = []
        for frag_id in range(1, n_frags + 1):
            frag_mask = eroded_labels == frag_id
            if np.sum(frag_mask) < min_room_cells:
                continue
            valid_frag_ids.append(frag_id)
            dist = distance_transform_edt(~frag_mask)
            closer = (dist < min_dist) & region_mask
            min_dist[closer] = dist[closer]
            nearest_label[closer] = frag_id

        if len(valid_frag_ids) <= 1:
            continue

        # ── Extract all Voronoi boundaries ──
        # Doorway sealing (run before flood-fill) already handles most room
        # separations.  For the remaining oversized regions the Voronoi geometry
        # is more reliable (smaller blobs, better-centred fragments), so accept
        # all boundaries whose total size is within 20% of the region.
        boundary = np.zeros_like(region_mask, dtype=bool)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted = np.zeros_like(nearest_label)
            if dy == -1:   shifted[:-1, :] = nearest_label[1:, :]
            elif dy == 1:  shifted[1:, :]  = nearest_label[:-1, :]
            elif dx == -1: shifted[:, :-1] = nearest_label[:, 1:]
            elif dx == 1:  shifted[:, 1:]  = nearest_label[:, :-1]
            boundary |= (
                (nearest_label != shifted) &
                (nearest_label > 0) & (shifted > 0) &
                region_mask
            )

        n_boundary = int(np.sum(boundary))
        if n_boundary > 0 and n_boundary < region_size * 0.20:
            voronoi_barrier |= boundary
            splits += 1
            frag_areas = sorted(
                [np.sum(nearest_label == fid) * grid_res ** 2
                 for fid in valid_frag_ids],
                reverse=True
            )
    if splits > 0:
        combined_barrier = combined_barrier | voronoi_barrier
        walkable_grid = apartment_interior & ~combined_barrier
        room_labels, n_regions = ndimage.label(
            walkable_grid, structure=label_structure
        )
        _ui(f"Voronoi: {splits} oversized split(s) → {n_regions} regions")

    return room_labels, n_regions, voronoi_barrier, combined_barrier


def _postprocess_rooms(room_labels, n_regions, combined_barrier, grid_res, config):
    for region_id in range(1, n_regions + 1):
        region_mask = room_labels == region_id
        region_filled = ndimage.binary_fill_holes(region_mask)
        new_cells = region_filled & ~region_mask & (room_labels == 0) & ~combined_barrier
        if np.sum(new_cells) > 0:
            room_labels[new_cells] = region_id

    region_areas = {}
    for region_id in range(1, n_regions + 1):
        n_cells = np.sum(room_labels == region_id)
        region_areas[region_id] = n_cells * grid_res ** 2

    sorted_regions = sorted(region_areas.items(), key=lambda x: x[1], reverse=True)

    min_width_cells = config.min_room_width_m / grid_res

    valid_regions = []
    discarded_regions = []
    for region_id, area in sorted_regions:
        if area < config.min_room_area_m2:
            discarded_regions.append((region_id, area))
            continue
        # Reject thin-strip Voronoi artifacts: bounding-box minimum dimension < min_room_width_m.
        # These arise when a Voronoi boundary runs parallel and very close to a wall,
        # creating a region only a few cells wide regardless of its area.
        rr, cc = np.where(room_labels == region_id)
        min_dim_cells = min(rr.max() - rr.min() + 1, cc.max() - cc.min() + 1)
        if min_dim_cells < min_width_cells:
            discarded_regions.append((region_id, area))
            continue
        if area >= config.min_room_area_m2:
            valid_regions.append((region_id, area))
        else:
            discarded_regions.append((region_id, area))

    return room_labels, valid_regions, discarded_regions


def _grid_mask_to_boundary_3d(room_grid_mask, origin, grid_res,
                              floor_height, vertical_axis, horiz_axes):
    """Trace a room's true outline from its grid mask and return a closed
    3D polygon ring (outer boundary) plus any inner rings (holes).

    Returns (outer_ring, holes) where each ring is a list of [x, y, z]
    points on the floor plane. Empty lists if the mask has no contour.
    """
    from skimage import measure
    contours = measure.find_contours(room_grid_mask.astype(float), 0.5)
    if not contours:
        return [], []

    # Cell-center convention matches grid_cells_to_2d_points (bbox/centroid),
    # so boundary_3d aligns symmetrically with bbox_3d (half-cell extension
    # on each side from the union of cell squares).
    def to_3d_ring(contour):
        ring = []
        for r, c in contour:
            x = origin[0] + (c + 0.5) * grid_res
            y = origin[1] + (r + 0.5) * grid_res
            p = [0.0, 0.0, 0.0]
            p[horiz_axes[0]] = round(float(x), 3)
            p[horiz_axes[1]] = round(float(y), 3)
            p[vertical_axis] = round(float(floor_height), 3)
            ring.append(p)
        return ring

    rings = [to_3d_ring(c) for c in contours]
    rings.sort(key=len, reverse=True)
    return rings[0], rings[1:]


def _compute_room_areas(valid_regions, room_labels, ceiling_coverage,
                        ceiling_points, grid_res, grid_info, config,
                        floor_height=0.0, vertical_axis=2, horiz_axes=(0, 1)):
    origin = grid_info['origin']
    rooms_data = []

    for room_idx, (region_id, grid_area) in enumerate(valid_regions, start=1):
        room_pts_2d = grid_cells_to_2d_points(room_labels, region_id, origin, grid_res)

        # Density-adaptive alpha: computed per-room from local point spacing
        room_alpha = compute_adaptive_alpha(room_pts_2d)
        alpha_area = compute_alpha_shape_area(room_pts_2d, alpha=room_alpha)

        # Prefer alpha_area; fall back to grid_area if alpha failed
        final_area = alpha_area if alpha_area > 0 else grid_area

        centroid = room_pts_2d.mean(axis=0)
        bbox_min = room_pts_2d.min(axis=0)
        bbox_max = room_pts_2d.max(axis=0)

        room_grid_mask = room_labels == region_id
        is_outdoor = False
        if config.ceiling_gap_enabled and len(ceiling_points) > 100:
            ceiling_in_room = np.sum(room_grid_mask & ceiling_coverage)
            room_cells = np.sum(room_grid_mask)
            ceiling_ratio = ceiling_in_room / max(room_cells, 1)
            is_outdoor = ceiling_ratio < 0.5

        # 3D bbox corners on the floor plane: horizontal bbox + floor Z
        corners_2d = [
            (float(bbox_min[0]), float(bbox_min[1])),
            (float(bbox_min[0]), float(bbox_max[1])),
            (float(bbox_max[0]), float(bbox_max[1])),
            (float(bbox_max[0]), float(bbox_min[1])),
        ]
        bbox_3d = []
        for u, v in corners_2d:
            c = [0.0, 0.0, 0.0]
            c[horiz_axes[0]] = round(u, 3)
            c[horiz_axes[1]] = round(v, 3)
            c[vertical_axis] = round(float(floor_height), 3)
            bbox_3d.append(c)

        boundary_3d, holes_3d = _grid_mask_to_boundary_3d(
            room_grid_mask, origin, grid_res,
            floor_height, vertical_axis, horiz_axes,
        )

        # Output-side polygon simplification (RDP + optional Manhattan snap).
        # Drives down rooms.json size while preserving corners and area.
        from segmentation.boundary_simplify import (
            simplify_room_polygon, ring_to_2d,
        )
        boundary_3d, holes_3d = simplify_room_polygon(
            boundary_3d, holes_3d,
            tolerance_m=config.boundary_simplify_tolerance_m,
            snap_deg=config.boundary_orthogonal_snap_deg,
            area_tol=config.boundary_area_tolerance,
            regularize_enabled=config.boundary_regularize_enabled,
            regularize_inlier_band_m=config.boundary_regularize_inlier_band_m,
            regularize_angle_tol_deg=config.boundary_regularize_angle_tol_deg,
            regularize_min_line_length_m=config.boundary_regularize_min_line_length_m,
            regularize_snap_deg=config.boundary_regularize_snap_deg,
        )

        # Headline area = shoelace of the *emitted* polygon (outer ring), so the
        # reported number matches the boundary the user sees and edits in the
        # Potree viewer (whose getArea() is the same outer-ring shoelace).
        # alpha/grid areas are retained below as in-memory diagnostics.
        # See segmentation/room_edit.py and the area-measurement SKILL.
        # Use columns [0,1] to match ring_to_2d (the emit path), so this area
        # is the shoelace of the exact polygon written to boundary_2d.
        from segmentation.room_edit import polygon_area
        poly_area = polygon_area([[p[0], p[1]] for p in boundary_3d])
        if poly_area <= 0:
            poly_area = final_area  # degenerate polygon -> keep alpha/grid value

        room_info = {
            'room_id': room_idx,
            'region_label': int(region_id),
            'area_m2': round(float(poly_area), 2),
            'area_grid_m2': round(float(grid_area), 2),
            'area_alpha_m2': round(float(alpha_area), 2),
            'is_outdoor': bool(is_outdoor),
            'centroid': [round(float(centroid[0]), 3), round(float(centroid[1]), 3)],
            'bbox_min': [round(float(bbox_min[0]), 3), round(float(bbox_min[1]), 3)],
            'bbox_max': [round(float(bbox_max[0]), 3), round(float(bbox_max[1]), 3)],
            'width_m': round(float(bbox_max[0] - bbox_min[0]), 2),
            'depth_m': round(float(bbox_max[1] - bbox_min[1]), 2),
            'floor_z': round(float(floor_height), 3),
            'bbox_3d': bbox_3d,
        }
        if config.boundary_emit_2d:
            room_info['boundary_2d'] = ring_to_2d(boundary_3d)
            room_info['holes_2d'] = [ring_to_2d(h) for h in holes_3d]
        else:
            room_info['boundary_3d'] = boundary_3d
            room_info['holes_3d'] = holes_3d
        rooms_data.append(room_info)

    return rooms_data


def _build_output_rooms(rooms_data, world_offset, horiz_axes,
                        vertical_axis_name):
    """Build the slim, native-frame room list written to ``_rooms.json``.

    Two jobs in one pass:

    1. **Re-frame** — re-add the preprocessing centering offset so coordinates
       are in the raw scan's native frame (``native = centered + world_offset``),
       which is what the backend renders. ``world_offset`` is a 3-vector indexed
       by world axis; 2D fields carry the two horizontal components, ``floor_z``
       the vertical component, 3D fields the full vector.
    2. **Slim** — keep only what the platform needs (identity, size, label
       point, boundary shape) and drop diagnostic/derivable fields:
       ``region_label``, ``area_grid_m2``, ``area_alpha_m2``, ``is_outdoor``,
       ``bbox_min``/``bbox_max``, ``width_m``/``depth_m``, ``bbox_3d`` — all
       recoverable from ``boundary_2d`` + ``floor_z`` or internal-only.

    ``rooms_data`` is left untouched (the room-map PNG still needs the full,
    centered dicts).
    """
    wo = np.zeros(3) if world_offset is None else np.asarray(world_offset, dtype=float)
    vert_axis = {'X': 0, 'Y': 1, 'Z': 2}[vertical_axis_name]
    off_u = float(wo[horiz_axes[0]])
    off_v = float(wo[horiz_axes[1]])
    off_z = float(wo[vert_axis])

    def shift_uv(pt):
        return [round(float(pt[0]) + off_u, 3), round(float(pt[1]) + off_v, 3)]

    def shift_xyz(pt):
        return [round(float(pt[0]) + float(wo[0]), 3),
                round(float(pt[1]) + float(wo[1]), 3),
                round(float(pt[2]) + float(wo[2]), 3)]

    rooms_out = []
    for r in rooms_data:
        slim = {
            'room_id': r['room_id'],
            'area_m2': r['area_m2'],
            'centroid': shift_uv(r['centroid']),
            'floor_z': round(float(r['floor_z']) + off_z, 3),
        }
        # Preserve whichever boundary representation was emitted upstream.
        if r.get('boundary_2d') is not None:
            slim['boundary_2d'] = [shift_uv(p) for p in r['boundary_2d']]
            slim['holes_2d'] = [[shift_uv(p) for p in h]
                                for h in r.get('holes_2d', [])]
        else:
            slim['boundary_3d'] = [shift_xyz(p) for p in r.get('boundary_3d', [])]
            slim['holes_3d'] = [[shift_xyz(p) for p in h]
                                for h in r.get('holes_3d', [])]
        rooms_out.append(slim)

    return rooms_out


def _save_json(rooms_data, run_folder, base_name, grid_res,
               vertical_axis_name, horiz_axes, config, world_offset=None):
    """Save room data as JSON."""
    total_area = sum(r['area_m2'] for r in rooms_data)
    indoor_area = sum(r['area_m2'] for r in rooms_data if not r['is_outdoor'])
    outdoor_area = sum(r['area_m2'] for r in rooms_data if r['is_outdoor'])

    # Encode storey index in the JSON metadata so the orchestrator's
    # cross-storey merger can wrap it into the platform-facing wrapper
    # without re-parsing the filename.
    storey_index = 1
    if "_storey_" in base_name:
        try:
            storey_index = int(base_name.rsplit("_storey_", 1)[1])
        except ValueError:
            storey_index = 1

    # Build the slim, native-frame room list (re-add centering offset + drop
    # diagnostic/derivable fields). Done here (JSON boundary) rather than
    # upstream so the room-map PNG keeps the full, centered dicts for overlays.
    rooms_out = _build_output_rooms(rooms_data, world_offset,
                                    horiz_axes, vertical_axis_name)
    wo_meta = [round(float(v), 6) for v in
               (np.zeros(3) if world_offset is None
                else np.asarray(world_offset, dtype=float))]

    output_json = {
        'metadata': {
            'apartment': base_name,
            'storey_index': storey_index,
            'run_folder': run_folder,
            'total_floor_area_m2': round(total_area, 2),
            'indoor_area_m2': round(indoor_area, 2),
            'outdoor_area_m2': round(outdoor_area, 2),
            'n_rooms': len(rooms_data),
            'grid_resolution_m': round(float(grid_res), 4),
            'vertical_axis': vertical_axis_name,
            'horizontal_axes': ['XYZ'[a] for a in horiz_axes],
            # Centering offset already baked into every coordinate below
            # (native = centered + world_offset). Recorded for traceability so
            # the backend can verify the frame without re-deriving it.
            'world_offset': wo_meta,
            'parameters': {
                'min_room_area_m2': config.min_room_area_m2,
                'wall_closing_iters': config.wall_closing_iters,
                'wall_erosion_iters': config.wall_erosion_iters,
                'connectivity': config.connectivity,
                'envelope_closing_iters': config.envelope_closing_iters,
                'floor_seed_dilation': config.floor_seed_dilation,
                'ceiling_gap_enabled': config.ceiling_gap_enabled,
                'bottleneck_enabled': config.bottleneck_enabled,
                'bottleneck_min_width_m': config.bottleneck_min_width_m,
                'bottleneck_max_width_m': config.bottleneck_max_width_m,
                'bottleneck_wall_search_m': config.bottleneck_wall_search_m,
                'bottleneck_max_aspect_ratio': config.bottleneck_max_aspect_ratio,
                'voronoi_enabled': config.voronoi_enabled,
            },
        },
        'rooms': rooms_out,
    }

    # Per-storey rooms.json is intermediate scratch — the orchestrator merges
    # all storeys' files into one platform-facing rooms.json under result/.
    from pipeline_paths import stage_dir
    rg_dir = stage_dir(run_folder, "region_growing")
    json_path = os.path.join(rg_dir, f"{base_name}_rooms.json")
    with open(json_path, 'w') as f:
        json.dump(output_json, f, indent=2)
    return json_path, total_area, indoor_area, outdoor_area


def _save_room_map(rooms_data, valid_regions, room_labels, combined_barrier,
                   wall_barrier, ceiling_barrier, bottleneck_barrier,
                   envelope_filled, floor_seed, walkable_grid, floor_grid,
                   grid_info, horiz_axes, run_folder, base_name, total_area):
    """Generate and save the 3-panel room map PNG."""
    origin = grid_info['origin']
    extent = grid_info['extent']
    pad = grid_info['pad']

    room_map = np.zeros_like(room_labels, dtype=int)
    for room_idx, (region_id, _) in enumerate(valid_regions, start=1):
        room_map[room_labels == region_id] = room_idx

    ROOM_COLORS = [
        '#E8E8E8',
        '#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#F44336',
        '#00BCD4', '#FFEB3B', '#795548', '#E91E63', '#607D8B',
        '#8BC34A', '#FF5722', '#3F51B5', '#009688', '#CDDC39',
        '#673AB7', '#FFC107', '#03A9F4', '#8D6E63', '#C2185B',
    ]

    n_colors_needed = len(valid_regions) + 1
    cmap_list = ROOM_COLORS[:n_colors_needed]
    while len(cmap_list) < n_colors_needed:
        cmap_list.append('#{:06x}'.format(np.random.randint(0, 0xFFFFFF)))

    cmap = ListedColormap(cmap_list)
    axis_labels = ['XYZ'[a] for a in horiz_axes]
    img_extent = [origin[0], extent[0], origin[1], extent[1]]

    fig, axes = plt.subplots(1, 3, figsize=(30, 10))

    # Room map
    ax = axes[0]
    room_display = np.ma.masked_where(room_map == 0, room_map)
    ax.imshow(room_display, origin='lower', cmap=cmap,
              vmin=0, vmax=n_colors_needed - 1,
              extent=img_extent, interpolation='nearest', alpha=0.7)

    wall_display = np.ma.masked_where(~combined_barrier, combined_barrier.astype(float))
    ax.imshow(wall_display, origin='lower', cmap=ListedColormap(['#333333']),
              extent=img_extent, interpolation='nearest', alpha=0.9)

    for room_info in rooms_data:
        cx, cy = room_info['centroid']
        area = room_info['area_m2']
        rid = room_info['room_id']
        outdoor_mark = " *" if room_info.get('is_outdoor') else ""
        ax.annotate(f"Room {rid}\n{area:.1f} m2{outdoor_mark}",
                    xy=(cx, cy), fontsize=9, fontweight='bold',
                    color='white', ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='black',
                              alpha=0.7, edgecolor='none'))

    legend_patches = []
    for room_info in rooms_data:
        rid = room_info['room_id']
        color = cmap_list[rid] if rid < len(cmap_list) else '#888888'
        label = f"Room {rid}: {room_info['area_m2']:.1f} m2"
        if room_info.get('is_outdoor'):
            label += " (outdoor)"
        legend_patches.append(mpatches.Patch(color=color, label=label))

    n_legend_cols = max(1, min(3, len(legend_patches) // 6 + 1))
    ax.legend(handles=legend_patches, loc='upper left',
              bbox_to_anchor=(0, -0.02), borderaxespad=0,
              ncol=n_legend_cols, fontsize=7,
              framealpha=0.9, title=f"Total: {total_area:.1f} m2", title_fontsize=9)

    scale_len = 1.0
    x_start = origin[0] + pad
    y_start = origin[1] + pad * 0.5
    ax.plot([x_start, x_start + scale_len], [y_start, y_start], 'k-', linewidth=3)
    ax.text(x_start + scale_len / 2, y_start + pad * 0.3, '1 m',
            ha='center', fontsize=8, fontweight='bold')

    ax.set_xlabel(f'{axis_labels[0]} (m)', fontsize=10)
    ax.set_ylabel(f'{axis_labels[1]} (m)', fontsize=10)
    ax.set_title(f'Room Map -- {base_name}\n'
                 f'{len(rooms_data)} rooms | Total: {total_area:.1f} m2',
                 fontsize=12, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2, linewidth=0.5)

    # Schema-2.0 boundary_2d overlay (replaces the legacy diagnostic panel).
    # Shows the simplified room outlines that are actually written to rooms.json,
    # with a dot on every retained vertex so corner-survival is visible at a
    # glance. Uses the same per-room color as the room map for cross-reference.
    ax2 = axes[1]
    total_v = 0
    for room_info in rooms_data:
        rid = room_info['room_id']
        color = cmap_list[rid] if rid < len(cmap_list) else '#888888'
        outer = room_info.get('boundary_2d')
        holes = room_info.get('holes_2d', [])
        if outer is None:  # emit_2d=False path
            b3d = room_info.get('boundary_3d', [])
            outer = [[p[0], p[1]] for p in b3d]
            holes = [[[p[0], p[1]] for p in h] for h in room_info.get('holes_3d', [])]
        if not outer or len(outer) < 3:
            continue
        total_v += len(outer) + sum(len(h) for h in holes)
        ax2.add_patch(mpatches.Polygon(outer, closed=True, facecolor=color,
                                       edgecolor='black', linewidth=1.2, alpha=0.35))
        xs, ys = zip(*outer)
        ax2.plot(xs, ys, 'o', color='black', markersize=2.8, zorder=4)
        for h in holes:
            if len(h) < 3:
                continue
            ax2.add_patch(mpatches.Polygon(h, closed=True, facecolor='white',
                                           edgecolor='red', linewidth=1.0, zorder=5))
            hxs, hys = zip(*h)
            ax2.plot(hxs, hys, 'o', color='red', markersize=2.0, zorder=6)
        cx, cy = room_info['centroid']
        ax2.annotate(f"R{rid}\n{room_info['area_m2']:.1f} m2\n{len(outer)}v",
                     xy=(cx, cy), fontsize=8, fontweight='bold',
                     color='black', ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                               alpha=0.85, edgecolor=color, linewidth=1.2),
                     zorder=7)

    ax2.set_xlim(img_extent[0], img_extent[1])
    ax2.set_ylim(img_extent[2], img_extent[3])
    ax2.set_xlabel(f'{axis_labels[0]} (m)', fontsize=10)
    ax2.set_ylabel(f'{axis_labels[1]} (m)', fontsize=10)
    ax2.set_title(f'Schema 2.0 boundary_2d (RDP-simplified)  --  {total_v} vertices total',
                  fontsize=12, fontweight='bold')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.2, linewidth=0.5)

    #Barrier breakdown
    ax3 = axes[2]
    barrier_display = np.zeros((*wall_barrier.shape, 4))
    barrier_display[walkable_grid] = [0.92, 0.92, 0.92, 0.4]
    barrier_display[wall_barrier] = [0.15, 0.25, 0.55, 0.9]
    barrier_display[ceiling_barrier] = [0.9, 0.15, 0.15, 0.9]
    barrier_display[bottleneck_barrier] = [1.0, 0.6, 0.0, 0.9]

    ax3.imshow(barrier_display, origin='lower', extent=img_extent,
               interpolation='nearest')
    barrier_patches = [
        mpatches.Patch(color=[0.92, 0.92, 0.92], label='Walkable area'),
        mpatches.Patch(color=[0.15, 0.25, 0.55],
                       label=f'Wall barrier ({np.sum(wall_barrier):,})'),
        mpatches.Patch(color=[0.9, 0.15, 0.15],
                       label=f'Ceiling-gap barrier ({np.sum(ceiling_barrier):,})'),
        mpatches.Patch(color=[1.0, 0.6, 0.0],
                       label=f'Bottleneck barrier ({np.sum(bottleneck_barrier):,})'),
    ]
    ax3.legend(handles=barrier_patches, loc='upper left',
               bbox_to_anchor=(0, -0.02), borderaxespad=0,
               ncol=2, fontsize=7,
               framealpha=0.9, title='Barrier Types', title_fontsize=9)
    ax3.set_xlabel(f'{axis_labels[0]} (m)', fontsize=10)
    ax3.set_ylabel(f'{axis_labels[1]} (m)', fontsize=10)
    ax3.set_title('Barrier Breakdown: Walls + Ceiling-Gap + Bottlenecks',
                  fontsize=12, fontweight='bold')
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.2, linewidth=0.5)

    plt.tight_layout()

    # Publish the room map straight to the user-facing result/ folder.
    # For new layout this is <root>/result/; for legacy layout we keep
    # writing next to the other run-folder artifacts.
    from pipeline_paths import is_new_layout, result_dir as _result_dir
    if is_new_layout(run_folder):
        # ``run_folder`` may be the run dir or a storey subfolder. Walk up
        # until we find the run dir's parent (the input root).
        rd = run_folder
        while os.path.basename(rd).startswith("storey_"):
            rd = os.path.dirname(rd)
        root_dir = os.path.dirname(rd)
        result_path = _result_dir(root_dir)
        # Strip a trailing "_storey_N" so single-storey scans get the
        # clean ``<base>_room_map.png`` filename and multi-storey scans
        # get ``<base>_storey_N_room_map.png``.
        if "_storey_" in base_name:
            scan_base, suffix = base_name.rsplit("_storey_", 1)
            map_filename = f"{scan_base}_storey_{suffix}_room_map.png"
        else:
            map_filename = f"{base_name}_room_map.png"
        map_path = os.path.join(result_path, map_filename)
    else:
        map_path = os.path.join(run_folder, f"{base_name}_room_map.png")

    fig.savefig(map_path, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    return map_path


#  MAIN ENTRY POINT
def run_room_segmentation(run_folder, base_name, config=None):
    """
    Run the full room segmentation pipeline.

    Parameters
    ----------
    run_folder : str
        Path to the RANSAC output folder containing floor/walls .ply
        files, plane_models.npy, and optionally structural_filled.ply.
    base_name : str
        Base name prefix for input/output files (e.g. "headquarter").
    config : SegmentationConfig, optional
        Tunable parameters. Uses defaults if not provided.

    Returns
    -------
    dict
        Result containing rooms_data, json_path, map_path, and summary stats.
    """
    if config is None:
        config = SegmentationConfig()

    floor_pcd, walls_pcd, plane_data = _load_inputs(run_folder, base_name)
    world_offset = _load_world_offset(run_folder)

    ransac_threshold = plane_data['threshold']
    _ui(f"Loaded  floor {len(floor_pcd.points):,} pts · walls {len(walls_pcd.points):,} pts · thresh {ransac_threshold:.4f} m")

    floor_points = np.asarray(floor_pcd.points)
    wall_points = np.asarray(walls_pcd.points)

    all_pts = np.vstack([floor_points, wall_points])
    vertical_axis, horiz_axes, vertical_axis_name = detect_axes(all_pts)

    # ── Build grids ──
    structural_2d, floor_2d, wall_2d = _build_structural_envelope(
        floor_points, wall_points, horiz_axes
    )

    grid_res = auto_grid_resolution(floor_points)
    _ui(f"Grid resolution: {grid_res:.4f} m · vertical axis: {vertical_axis_name}")

    envelope_filled, floor_grid, wall_barrier, grid_info = _build_grids(
        structural_2d, floor_2d, wall_2d, grid_res, config
    )
    grid_info['run_folder'] = run_folder  # used by watershed gate trace log
    grid_info['base_name'] = base_name    # carries _storey_N for multi-storey log filenames

    # ── Wall-line barrier override (Approach A) ──
    doorways = []
    if config.wall_barrier_mode == "ransac_lines":
        wall_barrier, doorways = _build_wall_line_barrier(
            wall_points, plane_data, horiz_axes,
            grid_info['origin'], grid_res,
            grid_info['rows'], grid_info['cols'],
            run_folder, base_name, config,
        )

    # ── Augment wall barrier from REST points ──
    # remaining points contain wall fragments RANSAC missed.  Full-height
    # columns (floor-to-ceiling) at a given (x,y) are almost certainly
    # wall locations.  Thick blobs (furniture) are filtered out.
    # Layout-aware: rest.ply is a RANSAC artifact, rest_clustered.ply is a
    # clustering artifact. Search both stage dirs (and the run folder root
    # for legacy layouts).
    from pipeline_paths import stage_dir as _stage_dir
    _ransac_dir = _stage_dir(run_folder, "ransac", create=False)
    _cluster_dir = _stage_dir(run_folder, "clustering", create=False)
    rest_path = os.path.join(_ransac_dir, f"{base_name}_rest.ply")
    if not os.path.exists(rest_path):
        rest_path = os.path.join(_cluster_dir, f"{base_name}_rest_clustered.ply")
    if not os.path.exists(rest_path):
        # Legacy: flat under run folder
        rest_path = os.path.join(run_folder, f"{base_name}_rest.ply")
        if not os.path.exists(rest_path):
            rest_path = os.path.join(run_folder, f"{base_name}_rest_clustered.ply")
    if os.path.exists(rest_path):
        rest_pcd = load_point_cloud(rest_path)
        rest_points = np.asarray(rest_pcd.points)
        floor_height = np.median(floor_points[:, vertical_axis])
        height_range = plane_data['height_range']

        wall_barrier = augment_wall_barrier_from_rest(
            rest_points, wall_barrier, floor_height, height_range,
            vertical_axis, horiz_axes,
            grid_info['origin'], grid_res,
            grid_info['rows'], grid_info['cols'],
            min_height_coverage=config.rest_wall_min_height_coverage,
        )

    # ── Remove floating ghost-wall fragments ──
    wall_barrier = _remove_floating_wall_fragments(
        wall_barrier, grid_info, grid_res, config
    )

    # ── Seal doorway gaps before flood-fill ──
    doorway_seal = _seal_doorway_gaps(wall_barrier, grid_res, config)
    if np.any(doorway_seal):
        wall_barrier = wall_barrier | doorway_seal

    # ── Load ceiling (used as additional flood-fill seed + coverage signal) ──
    ceiling_grid = None
    ceiling_path = os.path.join(_ransac_dir, f"{base_name}_ceiling.ply")
    if not os.path.exists(ceiling_path):
        ceiling_path = os.path.join(run_folder, f"{base_name}_ceiling.ply")
    if os.path.exists(ceiling_path):
        ceiling_pcd = load_point_cloud(ceiling_path)
        ceiling_pts = np.asarray(ceiling_pcd.points)[:, horiz_axes]
        ceiling_grid = points_to_grid(
            ceiling_pts, grid_info['origin'], grid_res,
            grid_info['rows'], grid_info['cols']
        )

    # ── Compute apartment interior ──
    # Seeded by floor AND ceiling points so rooms whose floors are blocked by
    # furniture still get reached by the flood-fill.
    apartment_interior, floor_seed = _compute_apartment_interior(
        envelope_filled, floor_grid, wall_barrier, grid_info, config,
        ceiling_grid=ceiling_grid
    )

    # ── Floor coverage constraint: remove phantom interior ──
    # A cell is kept if it is close to EITHER a floor point OR a ceiling
    # point.  Ceiling is almost never occluded by furniture, so it is a
    # reliable signal that a cell belongs to the real room interior even
    # when floor points are missing (furniture-occluded areas).
    if config.floor_coverage_max_dist_m > 0:
        coverage_iters = max(1, round(config.floor_coverage_max_dist_m / grid_res))
        struct_8conn = grid_info['struct_8conn']

        floor_coverage = ndimage.binary_dilation(
            floor_grid, struct_8conn, iterations=coverage_iters
        )

        structural_coverage = floor_coverage
        if ceiling_grid is not None and np.any(ceiling_grid):
            ceiling_coverage_cov = ndimage.binary_dilation(
                ceiling_grid, struct_8conn, iterations=coverage_iters
            )
            structural_coverage = floor_coverage | ceiling_coverage_cov

        apartment_interior = apartment_interior & structural_coverage

    # ── Barrier detection (ceiling-gap only if enabled) ──
    rows, cols = apartment_interior.shape
    ceiling_barrier = np.zeros((rows, cols), dtype=bool)
    ceiling_coverage = np.zeros((rows, cols), dtype=bool)

    if config.ceiling_gap_enabled:
        # Load ceiling only when needed for gap detection
        ceiling_path = os.path.join(_ransac_dir, f"{base_name}_ceiling.ply")
        if not os.path.exists(ceiling_path):
            ceiling_path = os.path.join(run_folder, f"{base_name}_ceiling.ply")
        if os.path.exists(ceiling_path):
            ceiling_pcd = load_point_cloud(ceiling_path)
            ceiling_2d = np.asarray(ceiling_pcd.points)[:, horiz_axes]
            ceiling_barrier, ceiling_coverage = _detect_ceiling_gaps(
                apartment_interior, ceiling_2d, grid_info, config
            )

    combined_barrier = wall_barrier | ceiling_barrier
    walkable_grid = apartment_interior & ~combined_barrier

    # ── Region growing (label connected components) ──
    if config.connectivity == 4:
        label_structure = ndimage.generate_binary_structure(2, 1)
    else:
        label_structure = ndimage.generate_binary_structure(2, 2)

    room_labels, n_regions = ndimage.label(walkable_grid, structure=label_structure)
    _ui(f"Flood-fill: {n_regions} initial regions")

    # ── Build RANSAC wall-plane data for saddle check (if enabled) ──
    floor_height = float(np.median(floor_points[:, vertical_axis]))
    plane_eqs, ransac_threshold_3d = _build_wall_plane_data(plane_data, config)

    # Room splitting: watershed (new) or bottleneck (legacy)
    if config.room_split_mode == "watershed":
        room_labels, n_regions, bottleneck_barrier, combined_barrier = (
            _split_rooms_watershed(
                room_labels, n_regions, apartment_interior, combined_barrier,
                wall_barrier, grid_res, grid_info, config,
                plane_eqs=plane_eqs,
                ransac_threshold=ransac_threshold_3d if ransac_threshold_3d else ransac_threshold,
                floor_height=floor_height,
                vertical_axis=vertical_axis,
                horiz_axes=horiz_axes,
            )
        )
        voronoi_barrier = np.zeros_like(apartment_interior, dtype=bool)
    else:
        # Legacy: bottleneck detection + Voronoi oversized splitting
        room_labels, n_regions, bottleneck_barrier, combined_barrier = _detect_bottlenecks(
            room_labels, n_regions, apartment_interior, combined_barrier,
            wall_barrier, grid_res, grid_info, config
        )
        voronoi_barrier = np.zeros_like(apartment_interior, dtype=bool)
        if config.voronoi_enabled:
            room_labels, n_regions, voronoi_barrier, combined_barrier = _split_oversized_rooms(
                room_labels, n_regions, apartment_interior, combined_barrier,
                wall_barrier, grid_res, grid_info, config
            )
    walkable_grid = apartment_interior & ~combined_barrier

    # ── Post-processing ──
    room_labels, valid_regions, discarded_regions = _postprocess_rooms(
        room_labels, n_regions, combined_barrier, grid_res, config
    )

    # ── Compute areas ──
    rooms_data = _compute_room_areas(
        valid_regions, room_labels, ceiling_coverage,
        np.empty((0, 3)), grid_res, grid_info, config,
        floor_height=floor_height,
        vertical_axis=vertical_axis,
        horiz_axes=horiz_axes,
    )

    # ── Filter outdoor rooms ──
    if config.exclude_outdoor:
        n_before = len(rooms_data)
        indoor_rooms = [r for r in rooms_data if not r.get('is_outdoor')]
        n_excluded = n_before - len(indoor_rooms)
        if n_excluded > 0:
            new_valid_regions = []
            for new_idx, room in enumerate(indoor_rooms, start=1):
                for region_id, area in valid_regions:
                    if region_id == room['region_label']:
                        new_valid_regions.append((region_id, area))
                        break
                room['room_id'] = new_idx
            valid_regions = new_valid_regions
            rooms_data = indoor_rooms

    # ── Save outputs ──
    json_path, total_area, indoor_area, outdoor_area = _save_json(
        rooms_data, run_folder, base_name, grid_res,
        vertical_axis_name, horiz_axes, config, world_offset
    )

    # Merge voronoi barriers into bottleneck display for the room map
    all_split_barriers = bottleneck_barrier | voronoi_barrier
    map_path = _save_room_map(
        rooms_data, valid_regions, room_labels, combined_barrier,
        wall_barrier, ceiling_barrier, all_split_barriers,
        envelope_filled, floor_seed, walkable_grid, floor_grid,
        grid_info, horiz_axes, run_folder, base_name, total_area,
    )

    # ── Summary ──
    _ui(f"{len(rooms_data)} room(s) · total {total_area:.2f} m²"
        + (f" · {len(discarded_regions)} tiny region(s) discarded"
           if discarded_regions else ""))
    for r in rooms_data:
        outdoor_tag = "  [outdoor]" if r.get('is_outdoor') else ""
        _ui(f"  Room {r['room_id']:2d}   {r['area_m2']:6.2f} m²"
            f"   {r['width_m']:.1f} × {r['depth_m']:.1f} m{outdoor_tag}")

    return {
        'rooms_data': rooms_data,
        'json_path': json_path,
        'map_path': map_path,
        'total_area_m2': total_area,
        'indoor_area_m2': indoor_area,
        'outdoor_area_m2': outdoor_area,
        'grid_resolution_m': grid_res,
        'room_labels': room_labels,
        'n_rooms': len(rooms_data),
    }


if __name__ == "__main__":
    _run_folder = r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542\office\office_bill_clearer_version\Storey_2\Run_2026-04-30_14-12-14"
    _base_name = "office_bill_clearer_version_storey_2"

    result = run_room_segmentation(_run_folder, _base_name)
