import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.neighbors import KDTree
from sklearn.cluster import OPTICS
from scipy import ndimage
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "preprocessing"))
from file_loader import load_point_cloud

# ── Claude-Code-style reporter plumbing ───────────────────────────────────────
# ``_ui(msg)`` emits a sub-bullet under the active reporter stage.
# ``_ui_progress(key, label, current, total)`` emits an in-place-updating
# progress bullet (subsequent calls with the same ``key`` replace the
# previous one instead of appending). ``_dprint`` is a silent-by-default
# diagnostic print — enable with ``PIPELINE_DEBUG=1``.
_DEBUG = os.environ.get("PIPELINE_DEBUG", "").lower() in ("1", "true", "yes", "on")

def _dprint(*args, **kwargs):
    if _DEBUG:
        print(*args, **kwargs)

_UI_MARKER = "\x1eUI\x1e"
_UI_PROGRESS = "\x1eUIP\x1e"

def _ui(msg: str) -> None:
    print(f"{_UI_MARKER}{msg}", flush=True)

def _ui_progress(key: str, label: str, current: int, total: int) -> None:
    # Field separator must match the reporter's parser.
    print(f"{_UI_PROGRESS}{key}\x1f{label}\x1f{current}\x1f{total}", flush=True)


# ── Module-level constants ────────────────────────────────────────────────────
MIN_CLUSTER_POINTS = 200

CLUSTERING_EPS_MULTIPLIER = 5
CLUSTERING_EPS_MAX = 0.06
CLUSTERING_MIN_POINTS = 5

WALL_RECLAIM_HEIGHT_RATIO = 0.30

# Door panel detection thresholds
DOOR_MAX_HORIZ_SPAN_M = 1.5
DOOR_MAX_FOOTPRINT_M2 = 0.50
DOOR_MIN_HEIGHT_RATIO = 0.55

# Ceiling-hung infrastructure detection
CEILING_INFRA_MIN_BOTTOM_RATIO = 0.40

# Wall-attached furniture (Filter A): a cluster that reaches the floor and is
# tall enough to look wall-like is reclaimed as furniture if its top is more
# than this many metres below the ceiling. Catches counter-backs (~0.9 m tall)
# and lower/mid cabinets without affecting full-height walls or half-walls
# whose top sits close to the ceiling.
FURNITURE_MIN_CEILING_GAP = 0.40

# Wall-attached furniture (Filter B, plane-pair): two RANSAC wall planes that
# are nearly parallel and offset by a small interior distance are likely a
# real wall + a furniture surface in front of it (kitchen counter face, full-
# height cabinet). The shorter-extent plane is reclaimed; the floor-to-ceiling
# plane is kept. Vertical-extent ratio is the safeguard that protects real
# parallel walls (corridors, alcoves) — both span similar height, ratio ~1.0.
FURNITURE_PARALLEL_MIN_OFFSET = 0.05
FURNITURE_PARALLEL_MAX_OFFSET = 0.70
FURNITURE_PARALLEL_COS_ALIGN = 0.85
FURNITURE_PARALLEL_VERT_RATIO = 0.70

# Wall-attached furniture (Filter E, column-based): for each horizontal grid
# cell of wall points, a real wall column has presence in BOTH the near-floor
# and near-ceiling bands. A column with points only in the lower band is a
# counter-back / lower cabinet face; only in the upper band is an upper
# cabinet face / ceiling soffit. Dilation rescues sparse-coverage cells
# adjacent to confirmed full-height columns (handles scan gaps).
FILTER_E_ENABLED = True
FILTER_E_GRID_RES = 0.10
FILTER_E_NEAR_BAND_RATIO = 0.20
FILTER_E_MIN_PTS_PER_CELL = 3
FILTER_E_DILATION_ITERS = 1
FILTER_E_MAX_REMOVE_FRACTION = 0.50

# Oversized cluster splitting
REFINEMENT_EPS_FACTOR = 0.7
REFINEMENT_MIN_POINTS = 5
REFINEMENT_MIN_CLUSTER = 200
MAX_SINGLE_OBJECT_EXTENT = 2.5
MAX_SINGLE_OBJECT_POINTS = 15000
MAX_SUB_CLUSTERS = 30

# Gap fill colors
FLOOR_COLOR = [0.2, 0.8, 0.2]
CEILING_COLOR = [0.8, 0.8, 0.2]
WALL_COLOR = [0.2, 0.4, 0.8]


# ── Helper functions ──────────────────────────────────────────────────────────

def point_to_plane_distance_single(point, plane_eq):
    """Signed distance from a point to a plane [a,b,c,d]."""
    a, b, c, d = plane_eq
    return abs(a * point[0] + b * point[1] + c * point[2] + d) / np.sqrt(a**2 + b**2 + c**2)


def compute_pca_shape(points):
    """Compute PCA eigenvalues and shape descriptors for a point cluster."""
    cov = np.cov(points.T)
    eigenvalues = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eigenvalues = np.maximum(eigenvalues, 1e-10)

    l1, l2, l3 = eigenvalues
    eigenvectors = np.linalg.eigh(cov)[1][:, ::-1]  # columns = eigenvectors, descending

    return {
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'linearity':  (l1 - l2) / l1,
        'planarity':  (l2 - l3) / l1,
        'sphericity': l3 / l1,
        'thickness_ratio': np.sqrt(l3) / (np.sqrt(l1) + 1e-10),
    }


def is_near_any_wall_plane(cluster_points, wall_plane_eqs, pca_normal,
                           plane_dist_thresh=0.08, normal_align_thresh=0.80):
    """
    Check if a cluster is coplanar with / parallel to a known wall plane.
    Returns True if the cluster centroid is close to a wall plane AND
    the cluster's thinnest PCA axis is aligned with that wall's normal.
    """
    if not wall_plane_eqs:
        return False

    centroid = cluster_points.mean(axis=0)

    for plane_eq in wall_plane_eqs:
        a, b, c, d = plane_eq
        wall_normal = np.array([a, b, c])
        wall_normal /= np.linalg.norm(wall_normal)

        dist = point_to_plane_distance_single(centroid, plane_eq)
        normal_dot = abs(np.dot(pca_normal, wall_normal))

        if dist < plane_dist_thresh and normal_dot > normal_align_thresh:
            return True

    return False


def classify_cluster(points, vertical_axis, height_min, height_max, height_range,
                     wall_plane_eqs, wall_points_tree=None, n_points_total=0):
    """
    Classify a DBSCAN cluster by geometric shape analysis.

    Returns: ('furniture', reason) | ('door_or_wall', reason) | ('noise', reason)
    """
    n = len(points)

    # === Bounding box geometry ===
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    extent = bbox_max - bbox_min
    h_span = extent[vertical_axis]
    thickness = extent.min()  # thinnest dimension

    horiz_axes = [i for i in range(3) if i != vertical_axis]
    footprint_w = extent[horiz_axes[0]]
    footprint_d = extent[horiz_axes[1]]
    footprint_area = footprint_w * footprint_d
    volume = extent[0] * extent[1] * extent[2]

    # === Vertical position ===
    bottom = bbox_min[vertical_axis]
    top = bbox_max[vertical_axis]
    grounded = bottom <= (height_min + height_range * 0.15)
    reaches_ceiling = top >= (height_min + height_range * 0.80)
    near_floor = bottom <= (height_min + height_range * 0.25)

    # === PCA shape analysis ===
    pca = compute_pca_shape(points)
    planarity = pca['planarity']
    linearity = pca['linearity']
    sphericity = pca['sphericity']
    thickness_ratio = pca['thickness_ratio']

    # The thinnest PCA axis (smallest eigenvalue) = cluster's "normal"
    pca_thin_axis = pca['eigenvectors'][:, 2]  # 3rd eigenvector = thinnest direction

    # How vertical is the thinnest axis? For walls/doors it should be horizontal
    thin_axis_vertical_component = abs(pca_thin_axis[vertical_axis])

    # === Wall-proximity check ===
    near_wall_plane = is_near_any_wall_plane(
        points, wall_plane_eqs, pca_thin_axis,
        plane_dist_thresh=0.10, normal_align_thresh=0.75
    )

    # Close to existing wall surface?
    close_to_wall_surface = False
    if wall_points_tree is not None:
        centroid = points.mean(axis=0)
        d, _ = wall_points_tree.query(centroid.reshape(1, -1), k=1)
        close_to_wall_surface = d[0][0] < 0.30

    # ─────────────────────────────────────────────────────
    # RULE 0: CEILING-ATTACHED OBJECTS → FURNITURE
    # ─────────────────────────────────────────────────────
    if not near_floor and not grounded:
        return 'furniture', (f"ceiling_attached bottom={bottom:.2f} "
                             f"h={h_span:.2f}m not_grounded")

    # ─────────────────────────────────────────────────────
    # RULE 1: DOOR / WALL FRAGMENT DETECTION
    # ─────────────────────────────────────────────────────
    is_planar = (planarity > 0.35) or (thickness < 0.10) or (thickness_ratio < 0.08)
    is_tall = h_span > height_range * 0.40
    is_thin_slab = thickness < 0.12
    thin_axis_is_horizontal = thin_axis_vertical_component < 0.40

    # Filter C — wall-attached furniture safeguards. Two characteristics
    # distinguish furniture from real walls in REST:
    #   • partial-height: top sits well below ceiling (counter-backs, uppers)
    #   • cabinet-thick: bottom-to-top thickness exceeds typical wall depth
    gap_to_ceiling = (height_min + height_range) - top
    is_partial_height = (not reaches_ceiling) and (gap_to_ceiling > FURNITURE_MIN_CEILING_GAP)
    is_wall_thickness = thickness <= 0.30

    if is_planar and is_tall and is_thin_slab and thin_axis_is_horizontal:
        return 'door_or_wall', (f"planar({planarity:.2f}) tall({h_span:.2f}m) "
                                f"thin({thickness:.3f}m) horiz_normal")

    if is_tall and near_wall_plane and is_planar and not is_partial_height:
        return 'door_or_wall', (f"tall({h_span:.2f}m) near_wall_plane "
                                f"planar({planarity:.2f})")

    if grounded and reaches_ceiling and h_span > height_range * 0.55:
        if (is_planar or is_thin_slab) and is_wall_thickness:
            return 'door_or_wall', (f"full_height({h_span:.2f}m) grounded+ceiling "
                                    f"planar({planarity:.2f}) thin({thickness:.3f}m)")

    if is_tall and is_thin_slab and close_to_wall_surface:
        return 'door_or_wall', (f"tall({h_span:.2f}m) thin({thickness:.3f}m) "
                                f"close_to_wall")

    # ─────────────────────────────────────────────────────
    # RULE 2: NOISE / PEOPLE / FLOATING DEBRIS
    # ─────────────────────────────────────────────────────
    if not near_floor and extent.max() < 0.40 and n < 3000:
        return 'noise', f"floating(bottom={bottom:.2f}) small({extent.max():.2f}m)"

    is_person_shaped = (
        0.4 < h_span < 2.0 and
        footprint_area < 0.6 and
        sphericity > 0.03 and
        not is_planar and
        n < 8000
    )
    if is_person_shaped and not grounded:
        return 'noise', (f"person_shaped h={h_span:.2f}m "
                         f"footprint={footprint_area:.2f}m² floating")

    if volume < 0.01 and n < 500:
        return 'noise', f"tiny_volume({volume:.4f}m³) few_points({n})"

    if not near_floor and thickness < 0.03 and n < 2000:
        return 'noise', f"thin_sliver({thickness:.3f}m) floating"

    # ─────────────────────────────────────────────────────
    # RULE 3: FURNITURE (default — only these get removed)
    # ─────────────────────────────────────────────────────
    if grounded and volume > 0.02 and n > MIN_CLUSTER_POINTS:
        return 'furniture', (f"grounded vol={volume:.3f}m³ "
                             f"h={h_span:.2f}m pts={n}")

    if near_floor and footprint_area > 0.15 and n > MIN_CLUSTER_POINTS:
        return 'furniture', (f"near_floor footprint={footprint_area:.2f}m² "
                             f"h={h_span:.2f}m pts={n}")

    if not is_planar and close_to_wall_surface and volume > 0.03 and n > 500:
        return 'furniture', f"wall_mounted vol={volume:.3f}m³ pts={n}"

    return 'furniture', f"unclassified — removing as furniture (pts={n})"


def get_plane_basis(normal):
    """Create two orthonormal vectors lying on the plane."""
    normal = normal / np.linalg.norm(normal)
    if abs(normal[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)
    return u, v


def fill_plane_gaps(points, normal, grid_res, closing_iters=3,
                    oversample=2, max_grid_cells=10_000_000):
    """
    Fill holes in a planar point cloud using morphological infill.

    Steps:
      1. Project points onto the plane's local 2D coordinate system
      2. Build a binary occupancy grid
      3. Morphological closing to bridge small inter-point gaps
      4. binary_fill_holes to fill enclosed furniture-shaped holes
      5. New fill cells = (filled result) minus (original occupied cells)
      6. Generate oversampled fill points with random jitter
      7. Project fill cells back to 3D on the plane

    Returns: Nx3 array of new 3D fill points (empty array if nothing to fill)
    """
    if len(points) < 100:
        return np.empty((0, 3))

    normal = normal / np.linalg.norm(normal)
    u, v = get_plane_basis(normal)

    origin = points.mean(axis=0)
    rel = points - origin
    u_coords = rel @ u
    v_coords = rel @ v

    pad = grid_res * 3
    u_min = u_coords.min() - pad
    v_min = v_coords.min() - pad
    u_max = u_coords.max() + pad
    v_max = v_coords.max() + pad

    cols = int(np.ceil((u_max - u_min) / grid_res)) + 1
    rows = int(np.ceil((v_max - v_min) / grid_res)) + 1

    if rows * cols > max_grid_cells:
        _dprint(f"    WARNING: Grid too large ({rows}x{cols}), skipping this surface")
        return np.empty((0, 3))

    occupancy = np.zeros((rows, cols), dtype=bool)
    ci = np.clip(((u_coords - u_min) / grid_res).astype(int), 0, cols - 1)
    ri = np.clip(((v_coords - v_min) / grid_res).astype(int), 0, rows - 1)
    occupancy[ri, ci] = True

    struct = ndimage.generate_binary_structure(2, 2)  # 8-connectivity
    closed = ndimage.binary_closing(occupancy, struct, iterations=closing_iters)
    filled = ndimage.binary_fill_holes(closed)

    fill_mask = filled & ~occupancy

    fill_rows, fill_cols = np.where(fill_mask)
    if len(fill_rows) == 0:
        return np.empty((0, 3))

    n_fill_cells = len(fill_rows)

    sub_res = grid_res / oversample
    all_fill_u = []
    all_fill_v = []

    for su in range(oversample):
        for sv in range(oversample):
            jitter_u = np.random.uniform(0, sub_res, n_fill_cells)
            jitter_v = np.random.uniform(0, sub_res, n_fill_cells)
            sub_u = fill_cols * grid_res + u_min + su * sub_res + jitter_u
            sub_v = fill_rows * grid_res + v_min + sv * sub_res + jitter_v
            all_fill_u.append(sub_u)
            all_fill_v.append(sub_v)

    fill_u = np.concatenate(all_fill_u)
    fill_v = np.concatenate(all_fill_v)

    fill_3d = origin + np.outer(fill_u, u) + np.outer(fill_v, v)

    return fill_3d


def extend_floor_with_ceiling_mask(floor_pts, ceiling_pts, floor_plane_model,
                                   grid_res, vertical_axis, oversample=2,
                                   ceiling_closing_iters=3, max_grid_cells=10_000_000):
    """
    Extend the floor point cloud to cover every XY location where ceiling exists.

    Furniture occludes the floor from the scanner but almost never occludes
    the ceiling. Any XY cell that has ceiling but no floor is furniture-occlusion
    — synthesize floor points there using the floor plane equation.

    Returns: (K, 3) array of new floor points to add
    """
    if len(floor_pts) < 100 or len(ceiling_pts) < 100:
        return np.empty((0, 3))

    horiz_axes = [i for i in range(3) if i != vertical_axis]

    floor_2d = floor_pts[:, horiz_axes]
    ceil_2d = ceiling_pts[:, horiz_axes]

    all_2d = np.vstack([floor_2d, ceil_2d])
    pad = grid_res * 3
    u_min = all_2d[:, 0].min() - pad
    v_min = all_2d[:, 1].min() - pad
    u_max = all_2d[:, 0].max() + pad
    v_max = all_2d[:, 1].max() + pad

    cols = int(np.ceil((u_max - u_min) / grid_res)) + 1
    rows = int(np.ceil((v_max - v_min) / grid_res)) + 1

    if rows * cols > max_grid_cells:
        _dprint(f"    WARNING: Ceiling-mask grid too large ({rows}x{cols}), skipping")
        return np.empty((0, 3))

    floor_occ = np.zeros((rows, cols), dtype=bool)
    fc = np.clip(((floor_2d[:, 0] - u_min) / grid_res).astype(int), 0, cols - 1)
    fr = np.clip(((floor_2d[:, 1] - v_min) / grid_res).astype(int), 0, rows - 1)
    floor_occ[fr, fc] = True

    ceil_occ = np.zeros((rows, cols), dtype=bool)
    cc = np.clip(((ceil_2d[:, 0] - u_min) / grid_res).astype(int), 0, cols - 1)
    cr = np.clip(((ceil_2d[:, 1] - v_min) / grid_res).astype(int), 0, rows - 1)
    ceil_occ[cr, cc] = True

    struct = ndimage.generate_binary_structure(2, 2)
    ceil_closed = ndimage.binary_closing(ceil_occ, struct, iterations=ceiling_closing_iters)
    ceil_mask = ndimage.binary_fill_holes(ceil_closed)

    floor_closed = ndimage.binary_closing(floor_occ, struct, iterations=3)
    floor_mask = ndimage.binary_fill_holes(floor_closed)

    extension_mask = ceil_mask & ~floor_mask

    ext_rows, ext_cols = np.where(extension_mask)
    if len(ext_rows) == 0:
        return np.empty((0, 3))

    n_ext = len(ext_rows)

    sub_res = grid_res / oversample
    u_out, v_out = [], []
    for su in range(oversample):
        for sv in range(oversample):
            ju = np.random.uniform(0, sub_res, n_ext)
            jv = np.random.uniform(0, sub_res, n_ext)
            u_out.append(ext_cols * grid_res + u_min + su * sub_res + ju)
            v_out.append(ext_rows * grid_res + v_min + sv * sub_res + jv)

    u_flat = np.concatenate(u_out)
    v_flat = np.concatenate(v_out)

    a, b, c, d = floor_plane_model
    pts_3d = np.zeros((len(u_flat), 3))
    pts_3d[:, horiz_axes[0]] = u_flat
    pts_3d[:, horiz_axes[1]] = v_flat

    if abs(c) > 1e-6 and vertical_axis == 2:
        pts_3d[:, 2] = -(a * u_flat + b * v_flat + d) / c
    elif abs(b) > 1e-6 and vertical_axis == 1:
        pts_3d[:, 1] = -(a * u_flat + c * v_flat + d) / b
    elif abs(a) > 1e-6 and vertical_axis == 0:
        pts_3d[:, 0] = -(b * u_flat + c * v_flat + d) / a
    else:
        pts_3d[:, vertical_axis] = floor_pts[:, vertical_axis].mean()

    return pts_3d


def extend_floor_with_wall_boundary(floor_pts, wall_pts, floor_normal, floor_origin,
                                    grid_res, vertical_axis, oversample=2,
                                    closing_iters=5, max_grid_cells=10_000_000):
    """
    Extend floor plane into areas bounded by walls but missing floor points.

    Projects wall base points + floor points onto the floor plane's 2D coordinate
    system, then fills the enclosed region and subtracts cells already covered
    by the standard gap fill.

    Returns: Nx3 array of new 3D floor extension points
    """
    if len(floor_pts) < 100 or len(wall_pts) < 100:
        return np.empty((0, 3))

    horiz_axes = [i for i in range(3) if i != vertical_axis]

    wall_h = wall_pts[:, vertical_axis]
    wall_h_range = wall_h.max() - wall_h.min()
    base_threshold = wall_h.min() + wall_h_range * 0.20
    wall_base_mask = wall_h <= base_threshold
    wall_base_pts = wall_pts[wall_base_mask]

    if len(wall_base_pts) < 50:
        return np.empty((0, 3))

    normal = floor_normal / np.linalg.norm(floor_normal)
    u, v = get_plane_basis(normal)

    origin = floor_origin

    rel_f = floor_pts - origin
    fu = rel_f @ u
    fv = rel_f @ v

    rel_w = wall_base_pts - origin
    wu = rel_w @ u
    wv = rel_w @ v

    all_u = np.concatenate([fu, wu])
    all_v = np.concatenate([fv, wv])

    pad = grid_res * 3
    u_min = all_u.min() - pad
    v_min = all_v.min() - pad
    u_max = all_u.max() + pad
    v_max = all_v.max() + pad

    cols = int(np.ceil((u_max - u_min) / grid_res)) + 1
    rows = int(np.ceil((v_max - v_min) / grid_res)) + 1

    if rows * cols > max_grid_cells:
        _dprint(f"    WARNING: Extension grid too large ({rows}x{cols}), skipping")
        return np.empty((0, 3))

    combined_occ = np.zeros((rows, cols), dtype=bool)
    ci = np.clip(((all_u - u_min) / grid_res).astype(int), 0, cols - 1)
    ri = np.clip(((all_v - v_min) / grid_res).astype(int), 0, rows - 1)
    combined_occ[ri, ci] = True

    floor_occ = np.zeros((rows, cols), dtype=bool)
    fci = np.clip(((fu - u_min) / grid_res).astype(int), 0, cols - 1)
    fri = np.clip(((fv - v_min) / grid_res).astype(int), 0, rows - 1)
    floor_occ[fri, fci] = True

    struct = ndimage.generate_binary_structure(2, 2)
    closed = ndimage.binary_closing(combined_occ, struct, iterations=closing_iters)
    filled = ndimage.binary_fill_holes(closed)

    floor_closed = ndimage.binary_closing(floor_occ, struct, iterations=3)
    floor_filled = ndimage.binary_fill_holes(floor_closed)

    extension_mask = filled & ~floor_filled

    ext_rows, ext_cols = np.where(extension_mask)
    if len(ext_rows) == 0:
        return np.empty((0, 3))

    n_ext = len(ext_rows)
    sub_res = grid_res / oversample
    all_ext_u = []
    all_ext_v = []

    for su in range(oversample):
        for sv in range(oversample):
            jitter_u = np.random.uniform(0, sub_res, n_ext)
            jitter_v = np.random.uniform(0, sub_res, n_ext)
            sub_u = ext_cols * grid_res + u_min + su * sub_res + jitter_u
            sub_v = ext_rows * grid_res + v_min + sv * sub_res + jitter_v
            all_ext_u.append(sub_u)
            all_ext_v.append(sub_v)

    ext_u = np.concatenate(all_ext_u)
    ext_v = np.concatenate(all_ext_v)

    ext_3d = floor_origin + np.outer(ext_u, u) + np.outer(ext_v, v)

    return ext_3d


# ── Main entry point ──────────────────────────────────────────────────────────

def run_clustering(run_folder, base_name, visualize=True):
    """
    Run the full DBSCAN clustering pipeline on a RANSAC output folder.

    Parameters
    ----------
    run_folder : str
        Path to the folder produced by RANSAC (contains *_rest.ply,
        *_walls.ply, *_floor.ply, *_ceiling.ply, *_plane_models.npy).
    base_name : str
        File prefix used by RANSAC (e.g. "map_lidar").
    visualize : bool
        Show Open3D visualisation windows when True. Set False when called
        from the automated pipeline to avoid blocking execution.

    Returns
    -------
    dict
        Summary: n_structural, n_furniture, n_fill, run_folder, base_name.
    """
    rest = load_point_cloud(os.path.join(run_folder, f"{base_name}_rest.ply"))
    floor_pcd = load_point_cloud(os.path.join(run_folder, f"{base_name}_floor.ply"))

    ceiling_path = os.path.join(run_folder, f"{base_name}_ceiling.ply")
    if os.path.isfile(ceiling_path):
        ceiling_pcd = load_point_cloud(ceiling_path)
    else:
        ceiling_pcd = o3d.geometry.PointCloud()
        _dprint(f"  WARNING: ceiling.ply not found — using empty ceiling")

    walls_path = os.path.join(run_folder, f"{base_name}_walls.ply")
    if os.path.isfile(walls_path):
        walls_pcd = load_point_cloud(walls_path)
    else:
        walls_pcd = o3d.geometry.PointCloud()
        _dprint(f"  WARNING: walls.ply not found — using empty walls")

    _dprint(f"  REST points:    {len(rest.points):,}")
    _dprint(f"  Floor points:   {len(floor_pcd.points):,}")
    _dprint(f"  Ceiling points: {len(ceiling_pcd.points):,}")
    _dprint(f"  Walls points:   {len(walls_pcd.points):,}")

    plane_data = np.load(
        os.path.join(run_folder, f"{base_name}_plane_models.npy"),
        allow_pickle=True
    ).item()

    RANSAC_THRESHOLD = plane_data['threshold']
    DBSCAN_EPS = plane_data['dbscan_eps']
    HEIGHT_RANGE = plane_data['height_range']

    WALL_PLANE_EQUATIONS = []
    if 'wall_planes' in plane_data:
        for plane_eq, n_pts in plane_data['wall_planes']:
            WALL_PLANE_EQUATIONS.append(np.array(plane_eq))

    CLUSTERING_EPS = min(RANSAC_THRESHOLD * CLUSTERING_EPS_MULTIPLIER, CLUSTERING_EPS_MAX)

    rest_points = np.asarray(rest.points)

    all_structural = np.vstack([
        np.asarray(floor_pcd.points),
        np.asarray(ceiling_pcd.points),
        np.asarray(walls_pcd.points),
        rest_points
    ])

    ranges = {
        'X': all_structural[:, 0].max() - all_structural[:, 0].min(),
        'Y': all_structural[:, 1].max() - all_structural[:, 1].min(),
        'Z': all_structural[:, 2].max() - all_structural[:, 2].min()
    }
    min_range_axis = min(ranges, key=ranges.get)
    VERTICAL_AXIS = {'X': 0, 'Y': 1, 'Z': 2}[min_range_axis]

    all_heights = all_structural[:, VERTICAL_AXIS]
    HEIGHT_MIN = np.percentile(all_heights, 2)
    HEIGHT_MAX = np.percentile(all_heights, 98)

    _dprint("RECLAIMING WALL-ATTACHED FURNITURE...")

    horiz_axes_wall = [i for i in range(3) if i != VERTICAL_AXIS]

    wall_points = np.asarray(walls_pcd.points)
    n_wall_before = len(wall_points)
    n_reclaimed = 0

    if n_wall_before > 100:
        wall_cluster_eps = DBSCAN_EPS * 0.5

        wall_labels = np.array(walls_pcd.cluster_dbscan(
            eps=wall_cluster_eps, min_points=10
        ))

        wall_max_label = wall_labels.max()

        keep_as_wall_indices = []
        reclaim_as_furniture_indices = []
        door_removed_indices = []
        ceiling_infra_indices = []
        n_reclaimed_clusters = 0
        n_doors_removed = 0
        n_ceiling_infra = 0
        n_partial_height = 0

        min_height_span = HEIGHT_RANGE * WALL_RECLAIM_HEIGHT_RATIO

        for label in range(wall_max_label + 1):
            cluster_mask = wall_labels == label
            cluster_indices = np.where(cluster_mask)[0]
            cluster_pts = wall_points[cluster_mask]

            if len(cluster_pts) < 20:
                reclaim_as_furniture_indices.extend(cluster_indices.tolist())
                continue

            cluster_h_min = cluster_pts[:, VERTICAL_AXIS].min()
            cluster_h_max = cluster_pts[:, VERTICAL_AXIS].max()
            cluster_h_span = cluster_h_max - cluster_h_min

            reaches_floor = cluster_h_min <= (HEIGHT_MIN + HEIGHT_RANGE * 0.20)
            reaches_ceiling = cluster_h_max >= (HEIGHT_MIN + HEIGHT_RANGE * 0.80)
            tall_enough = cluster_h_span >= min_height_span

            is_wall = tall_enough and reaches_floor

            if is_wall:
                hs0 = (cluster_pts[:, horiz_axes_wall[0]].max()
                       - cluster_pts[:, horiz_axes_wall[0]].min())
                hs1 = (cluster_pts[:, horiz_axes_wall[1]].max()
                       - cluster_pts[:, horiz_axes_wall[1]].min())
                footprint = hs0 * hs1

                is_door_panel = (
                    cluster_h_span >= HEIGHT_RANGE * DOOR_MIN_HEIGHT_RATIO
                    and max(hs0, hs1) <= DOOR_MAX_HORIZ_SPAN_M
                    and footprint <= DOOR_MAX_FOOTPRINT_M2
                )

                ceiling_only = reaches_ceiling and not reaches_floor
                bottom_above_floor = cluster_h_min > (
                    HEIGHT_MIN + HEIGHT_RANGE * CEILING_INFRA_MIN_BOTTOM_RATIO
                )
                is_ceiling_infra = ceiling_only and bottom_above_floor

                # Filter A — partial-height furniture (counter-backs, lower/mid
                # cabinets). Touches the floor and is tall enough to look
                # wall-like, but its top sits well below the ceiling.
                gap_to_ceiling = (HEIGHT_MIN + HEIGHT_RANGE) - cluster_h_max
                is_partial_height = (
                    not reaches_ceiling
                    and gap_to_ceiling > FURNITURE_MIN_CEILING_GAP
                )

                if is_door_panel:
                    door_removed_indices.extend(cluster_indices.tolist())
                    n_doors_removed += 1
                    _dprint(f"  [DOOR] Wall cluster {label}: {len(cluster_pts)} pts, "
                          f"h={cluster_h_span:.2f}m, "
                          f"footprint={footprint:.3f}m² ({hs0:.2f}×{hs1:.2f}m) "
                          f"→ removed as door panel")
                elif is_ceiling_infra:
                    ceiling_infra_indices.extend(cluster_indices.tolist())
                    n_ceiling_infra += 1
                    _dprint(f"  [DUCT] Wall cluster {label}: {len(cluster_pts)} pts, "
                          f"h={cluster_h_span:.2f}m, bottom={cluster_h_min:.2f}, "
                          f"footprint={footprint:.3f}m² ({hs0:.2f}×{hs1:.2f}m) "
                          f"→ removed as ceiling infrastructure")
                elif is_partial_height:
                    reclaim_as_furniture_indices.extend(cluster_indices.tolist())
                    n_partial_height += 1
                    _dprint(f"  [PARTIAL] Wall cluster {label}: {len(cluster_pts)} pts, "
                          f"h={cluster_h_span:.2f}m, top={cluster_h_max:.2f}, "
                          f"gap_to_ceiling={gap_to_ceiling:.2f}m "
                          f"→ reclaimed as wall-attached furniture")
                else:
                    keep_as_wall_indices.extend(cluster_indices.tolist())
            else:
                reclaim_as_furniture_indices.extend(cluster_indices.tolist())
                n_reclaimed_clusters += 1

        wall_noise_mask = wall_labels < 0
        if np.sum(wall_noise_mask) > 0:
            wall_noise_indices = np.where(wall_noise_mask)[0]
            reclaim_as_furniture_indices.extend(wall_noise_indices.tolist())

        n_reclaimed = len(reclaim_as_furniture_indices)

        if n_doors_removed > 0:
            doors_pcd = walls_pcd.select_by_index(door_removed_indices)
            doors_path = os.path.join(run_folder, f"{base_name}_doors_removed.ply")
            o3d.io.write_point_cloud(doors_path, doors_pcd)
            _dprint(f"  Removed {n_doors_removed} door panel(s) "
                  f"({len(door_removed_indices):,} pts) → saved to {doors_path}")

        if n_ceiling_infra > 0:
            infra_pcd = walls_pcd.select_by_index(ceiling_infra_indices)
            infra_path = os.path.join(run_folder, f"{base_name}_ceiling_infra_removed.ply")
            o3d.io.write_point_cloud(infra_path, infra_pcd)
            _dprint(f"  Removed {n_ceiling_infra} ceiling infrastructure cluster(s) "
                  f"({len(ceiling_infra_indices):,} pts) → saved to {infra_path}")

        has_any_removal = (
            (n_reclaimed > 0 or n_doors_removed > 0 or n_ceiling_infra > 0)
            and keep_as_wall_indices
        )
        if has_any_removal:
            if n_reclaimed > 0:
                reclaimed_cloud = walls_pcd.select_by_index(reclaim_as_furniture_indices)
                rest = rest + reclaimed_cloud
            walls_pcd = walls_pcd.select_by_index(keep_as_wall_indices)
        elif (n_reclaimed > 0 or n_doors_removed > 0 or n_ceiling_infra > 0) and not keep_as_wall_indices:
            n_reclaimed = 0
            n_doors_removed = 0
            n_ceiling_infra = 0
            n_partial_height = 0
        else:
            _dprint(f"  No furniture reclaimed from walls")

        if n_partial_height > 0:
            print(f"[Filter A] Reclaimed {n_partial_height} partial-height "
                  f"cluster(s) as wall-attached furniture")
    else:
        _dprint("  Skipping — insufficient wall points")

    # ────────────────────────────────────────────────────────────────────
    # Filter B — parallel-offset plane reclamation
    # ────────────────────────────────────────────────────────────────────
    # Wall-attached furniture (kitchen counter faces, lower/upper cabinet
    # fronts) is often fitted by RANSAC as its own wall plane parallel to
    # and offset from the real building wall. DBSCAN-based Phase 0 misses
    # these when the cluster bridges into the real wall via side panels or
    # scan noise, so the merged cluster reaches floor and ceiling. Working
    # at the plane-equation level bypasses DBSCAN entirely.
    if len(WALL_PLANE_EQUATIONS) >= 2 and len(walls_pcd.points) > 100:
        _dprint("FILTERING PARALLEL-OFFSET FURNITURE PLANES...")

        surviving_wall_pts = np.asarray(walls_pcd.points)
        n_planes_b = len(WALL_PLANE_EQUATIONS)

        plane_norms_b = []
        plane_ds_b = []
        plane_inliers_b = []
        plane_extents_b = []
        for plane_eq in WALL_PLANE_EQUATIONS:
            n_vec = plane_eq[:3]
            norm_n = np.linalg.norm(n_vec)
            if norm_n < 1e-9:
                plane_norms_b.append(None)
                plane_ds_b.append(0.0)
                plane_inliers_b.append(np.zeros(len(surviving_wall_pts), dtype=bool))
                plane_extents_b.append(0.0)
                continue
            n_unit = n_vec / norm_n
            d_unit = float(plane_eq[3]) / norm_n
            signed = surviving_wall_pts @ n_unit + d_unit
            mask = np.abs(signed) < RANSAC_THRESHOLD
            plane_norms_b.append(n_unit)
            plane_ds_b.append(d_unit)
            plane_inliers_b.append(mask)
            if mask.sum() >= 50:
                inlier_h = surviving_wall_pts[mask, VERTICAL_AXIS]
                plane_extents_b.append(float(inlier_h.max() - inlier_h.min()))
            else:
                plane_extents_b.append(0.0)

        furniture_plane_idx = set()
        for i in range(n_planes_b):
            if plane_norms_b[i] is None or plane_inliers_b[i].sum() < 50:
                continue
            for j in range(i + 1, n_planes_b):
                if plane_norms_b[j] is None or plane_inliers_b[j].sum() < 50:
                    continue
                cos_align = abs(float(plane_norms_b[i] @ plane_norms_b[j]))
                if cos_align < FURNITURE_PARALLEL_COS_ALIGN:
                    continue
                centroid_i = surviving_wall_pts[plane_inliers_b[i]].mean(axis=0)
                offset = abs(float(centroid_i @ plane_norms_b[j] + plane_ds_b[j]))
                if not (FURNITURE_PARALLEL_MIN_OFFSET < offset
                        < FURNITURE_PARALLEL_MAX_OFFSET):
                    continue
                ext_i = plane_extents_b[i]
                ext_j = plane_extents_b[j]
                if ext_i < FURNITURE_PARALLEL_VERT_RATIO * ext_j:
                    furniture_plane_idx.add(i)
                    _dprint(f"  [PARALLEL] Plane {i}: "
                            f"{int(plane_inliers_b[i].sum())} pts, "
                            f"extent={ext_i:.2f}m, parallel to plane {j} "
                            f"(extent={ext_j:.2f}m), offset={offset:.2f}m "
                            f"→ reclaimed as wall-attached furniture")
                elif ext_j < FURNITURE_PARALLEL_VERT_RATIO * ext_i:
                    furniture_plane_idx.add(j)
                    _dprint(f"  [PARALLEL] Plane {j}: "
                            f"{int(plane_inliers_b[j].sum())} pts, "
                            f"extent={ext_j:.2f}m, parallel to plane {i} "
                            f"(extent={ext_i:.2f}m), offset={offset:.2f}m "
                            f"→ reclaimed as wall-attached furniture")

        if furniture_plane_idx:
            furniture_mask = np.zeros(len(surviving_wall_pts), dtype=bool)
            for fi in furniture_plane_idx:
                furniture_mask |= plane_inliers_b[fi]
            # A point that's also an inlier of a real wall plane stays as wall
            for i in range(n_planes_b):
                if i in furniture_plane_idx or plane_norms_b[i] is None:
                    continue
                furniture_mask &= ~plane_inliers_b[i]

            n_parallel_removed = int(furniture_mask.sum())
            if n_parallel_removed > 0.5 * len(surviving_wall_pts):
                _dprint(f"  Aborting Filter B — would remove "
                        f"{n_parallel_removed:,} of {len(surviving_wall_pts):,} "
                        f"wall points (>50%)")
            elif n_parallel_removed > 0:
                furniture_indices = np.where(furniture_mask)[0]
                keep_indices = np.where(~furniture_mask)[0]
                reclaimed_cloud = walls_pcd.select_by_index(
                    furniture_indices.tolist())
                rest = rest + reclaimed_cloud
                walls_pcd = walls_pcd.select_by_index(keep_indices.tolist())
                print(f"[Filter B] Reclaimed {n_parallel_removed:,} pts from "
                      f"{len(furniture_plane_idx)} parallel-offset plane(s)")
            else:
                print("[Filter B] No exclusively-furniture-plane points to reclaim")
        else:
            print("[Filter B] No parallel-offset furniture planes detected")

    # ────────────────────────────────────────────────────────────────────
    # Filter E — column-based partial-height reclamation
    # ────────────────────────────────────────────────────────────────────
    # Operates on surviving wall points directly, bypassing DBSCAN and plane
    # equations. For each horizontal grid cell, a real-wall column has
    # near-floor AND near-ceiling presence; furniture columns have only one
    # (counter face / upper cabinet) or neither. Dilating the real-wall mask
    # by 1 cell rescues sparse-scan columns that belong to real walls.
    if FILTER_E_ENABLED and len(walls_pcd.points) > 100:
        wall_pts_e = np.asarray(walls_pcd.points)
        h_e = wall_pts_e[:, VERTICAL_AXIS]
        h_min_e = float(np.percentile(h_e, 2))
        h_max_e = float(np.percentile(h_e, 98))
        eff_range = h_max_e - h_min_e
        if eff_range > 0.5:
            floor_band = h_min_e + eff_range * FILTER_E_NEAR_BAND_RATIO
            ceil_band = h_max_e - eff_range * FILTER_E_NEAR_BAND_RATIO

            horiz_e = [a for a in range(3) if a != VERTICAL_AXIS]
            h2d_e = wall_pts_e[:, horiz_e]
            origin_e = h2d_e.min(axis=0)
            ci_e = ((h2d_e[:, 0] - origin_e[0]) / FILTER_E_GRID_RES).astype(int)
            ri_e = ((h2d_e[:, 1] - origin_e[1]) / FILTER_E_GRID_RES).astype(int)
            cols_e = int(ci_e.max()) + 1
            rows_e = int(ri_e.max()) + 1
            cell_e = ri_e * cols_e + ci_e
            n_cells_e = rows_e * cols_e

            pt_count = np.zeros(n_cells_e, dtype=np.int32)
            np.add.at(pt_count, cell_e, 1)
            has_floor_pt = np.zeros(n_cells_e, dtype=bool)
            has_ceil_pt = np.zeros(n_cells_e, dtype=bool)
            np.logical_or.at(has_floor_pt, cell_e, h_e <= floor_band)
            np.logical_or.at(has_ceil_pt, cell_e, h_e >= ceil_band)

            cell_active = pt_count >= FILTER_E_MIN_PTS_PER_CELL
            real_wall_2d = (cell_active & has_floor_pt & has_ceil_pt).reshape(rows_e, cols_e)
            if FILTER_E_DILATION_ITERS > 0:
                struct_8 = ndimage.generate_binary_structure(2, 2)
                real_wall_2d = ndimage.binary_dilation(
                    real_wall_2d, struct_8, iterations=FILTER_E_DILATION_ITERS)
            real_wall_flat = real_wall_2d.reshape(-1)
            is_furniture_cell = cell_active & ~real_wall_flat
            per_pt_furniture = is_furniture_cell[cell_e]

            n_e_remove = int(per_pt_furniture.sum())
            n_active = int(cell_active.sum())
            n_real_wall = int(real_wall_flat.sum())
            n_furn_cells = int(is_furniture_cell.sum())

            if n_e_remove > FILTER_E_MAX_REMOVE_FRACTION * len(wall_pts_e):
                print(f"[Filter E] Aborting — would remove "
                      f"{n_e_remove:,} of {len(wall_pts_e):,} wall pts "
                      f"(> {int(FILTER_E_MAX_REMOVE_FRACTION*100)}%)")
            elif n_e_remove > 0:
                furn_idx = np.where(per_pt_furniture)[0]
                keep_idx = np.where(~per_pt_furniture)[0]
                removed_cloud = walls_pcd.select_by_index(furn_idx.tolist())
                rest = rest + removed_cloud
                walls_pcd = walls_pcd.select_by_index(keep_idx.tolist())

                # Diagnostic write
                removed_path = os.path.join(
                    run_folder, f"{base_name}_filter_e_removed.ply")
                o3d.io.write_point_cloud(removed_path, removed_cloud)

                print(f"[Filter E] grid={FILTER_E_GRID_RES}m  "
                      f"band={FILTER_E_NEAR_BAND_RATIO}  "
                      f"dil={FILTER_E_DILATION_ITERS}  "
                      f"active={n_active:,}  realwall={n_real_wall:,}  "
                      f"furn_cells={n_furn_cells:,}")
                print(f"[Filter E] Reclaimed {n_e_remove:,} of "
                      f"{len(wall_pts_e):,} wall pts "
                      f"({100*n_e_remove/len(wall_pts_e):.1f}%) "
                      f"-> {removed_path}")
            else:
                print("[Filter E] No partial-height wall columns detected")

    rest_points = np.asarray(rest.points)

    _dprint("============ PERFORMING DBSCAN CLUSTERING ==========")

    labels = np.array(rest.cluster_dbscan(eps=CLUSTERING_EPS, min_points=CLUSTERING_MIN_POINTS))

    max_label = labels.max()

    for label in range(max_label + 1):
        cluster_size = np.sum(labels == label)
        if cluster_size < MIN_CLUSTER_POINTS:
            labels[labels == label] = -1

    unique_valid = sorted([l for l in np.unique(labels) if l >= 0])
    label_map = {old: new for new, old in enumerate(unique_valid)}
    label_map[-1] = -1
    labels = np.array([label_map[l] for l in labels])
    max_label = labels.max()

    _dprint(f"  Valid clusters remaining: {max_label + 1}")
    _dprint(f"  Total noise points:      {np.sum(labels < 0):,}")

    # Progress bar itself carries the "Splitting oversized clusters" label.
    refinement_eps = CLUSTERING_EPS * REFINEMENT_EPS_FACTOR
    rest_points = np.asarray(rest.points)
    next_label = max_label + 1
    n_splits = 0
    _split_total = max_label + 1

    for cluster_id in range(max_label + 1):
        # Refresh progress roughly 50 times to avoid spamming the reporter.
        if _split_total <= 50 or cluster_id % max(1, _split_total // 50) == 0:
            _ui_progress("split_oversize", "Splitting oversized clusters",
                         cluster_id, _split_total)

        cluster_mask = labels == cluster_id
        cluster_size = np.sum(cluster_mask)

        if cluster_size == 0:
            continue

        cluster_indices = np.where(cluster_mask)[0]
        cluster_pts = rest_points[cluster_mask]

        bbox_extent = cluster_pts.max(axis=0) - cluster_pts.min(axis=0)
        max_extent = bbox_extent.max()

        is_too_spread = max_extent > MAX_SINGLE_OBJECT_EXTENT
        is_too_large = cluster_size > MAX_SINGLE_OBJECT_POINTS

        if not (is_too_spread or is_too_large):
            continue

        reason = []
        if is_too_spread:
            reason.append(f"extent {max_extent:.2f}m")
        if is_too_large:
            reason.append(f"{cluster_size:,} pts")

        sub_cloud = rest.select_by_index(cluster_indices.tolist())
        sub_labels = np.array(sub_cloud.cluster_dbscan(
            eps=refinement_eps, min_points=REFINEMENT_MIN_POINTS
        ))

        valid_sub = [
            sl for sl in np.unique(sub_labels)
            if sl >= 0 and np.sum(sub_labels == sl) >= REFINEMENT_MIN_CLUSTER
        ]

        if len(valid_sub) <= 1:
            _dprint(f"  Cluster {cluster_id}: ({', '.join(reason)}) "
                  f"-> only {len(valid_sub)} valid sub-cluster, keeping as-is")
            continue

        if len(valid_sub) > MAX_SUB_CLUSTERS:
            _dprint(f"  Cluster {cluster_id}: ({', '.join(reason)}) "
                  f"-> {len(valid_sub)} sub-clusters (fragmented), keeping as-is")
            continue

        _dprint(f"  Cluster {cluster_id}: ({', '.join(reason)}) "
              f"-> split into {len(valid_sub)} sub-clusters")

        for sub_label in np.unique(sub_labels):
            sub_mask = sub_labels == sub_label
            original_indices = cluster_indices[sub_mask]
            sub_size = np.sum(sub_mask)

            if sub_label < 0 or sub_size < REFINEMENT_MIN_CLUSTER:
                labels[original_indices] = -1
            else:
                labels[original_indices] = next_label
                next_label += 1

        n_splits += 1

    # Final tick → progress bar reaches 100% before being replaced.
    _ui_progress("split_oversize", "Splitting oversized clusters",
                 _split_total, _split_total)

    unique_valid = sorted([l for l in np.unique(labels) if l >= 0])
    label_map = {old: new for new, old in enumerate(unique_valid)}
    label_map[-1] = -1
    labels = np.array([label_map[l] for l in labels])
    max_label = labels.max()

    _dprint(f"  Final cluster count: {max_label + 1}")
    _dprint(f"  Final noise points: {np.sum(labels < 0):,}")

    colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
    colors[labels < 0] = 0
    rest.colors = o3d.utility.Vector3dVector(colors[:, :3])

    _dprint("\n--- Segment Isolation & Attribute Extraction ---")

    floor_points = np.asarray(floor_pcd.points)
    if len(floor_points) > 0:
        pcd_tree = o3d.geometry.KDTreeFlann(floor_pcd)
        has_floor_reference = True
        _dprint(f"  Floor reference: {len(floor_points):,} points")
    else:
        has_floor_reference = False
        _dprint("  WARNING: No floor points for ground reference")

    segments = {}

    for sel in range(max_label + 1):
        segment = rest.select_by_index(np.where(labels == sel)[0])
        segment_points = np.asarray(segment.points)
        n_points = len(segment_points)

        if n_points == 0:
            continue

        segments[sel] = segment

    # ============================================================
    # CLUSTER CLASSIFICATION — PCA + GEOMETRIC SHAPE ANALYSIS
    # ============================================================

    _ui("Cluster classification (PCA + Geometry)")

    wall_pts_for_tree = np.asarray(walls_pcd.points)
    wall_kd_tree = None
    if len(wall_pts_for_tree) > 50:
        wall_kd_tree = KDTree(wall_pts_for_tree, leaf_size=40)

    classification_results = {}
    n_furniture = 0
    n_door_wall = 0
    n_noise_classified = 0
    n_keep_structural = 0

    for sel, segment in segments.items():
        seg_points = np.asarray(segment.points)

        if len(seg_points) < 10:
            classification_results[sel] = ('noise', 'too_few_points')
            n_noise_classified += 1
            continue

        label, reason = classify_cluster(
            seg_points, VERTICAL_AXIS, HEIGHT_MIN, HEIGHT_MAX, HEIGHT_RANGE,
            WALL_PLANE_EQUATIONS, wall_kd_tree
        )
        classification_results[sel] = (label, reason)

        if label == 'furniture':
            n_furniture += 1
        elif label == 'door_or_wall':
            n_door_wall += 1
        elif label == 'noise':
            n_noise_classified += 1
        else:
            n_keep_structural += 1

        _dprint(f"  Cluster {sel:3d}: {label:<16s} | {reason}")

    _dprint(f"\n  Classification summary:")
    _dprint(f"    Furniture (will remove):     {n_furniture}")
    _dprint(f"    Door/Wall (merge to walls):  {n_door_wall}")
    _dprint(f"    Noise (discard):             {n_noise_classified}")
    _dprint(f"    Keep structural (preserve):  {n_keep_structural}")

    _ui("Applying classification")

    furniture_segments = {}
    reclaim_to_walls = o3d.geometry.PointCloud()
    reclaim_to_structural = o3d.geometry.PointCloud()
    classified_noise = o3d.geometry.PointCloud()

    for sel, segment in segments.items():
        label, reason = classification_results[sel]

        if label == 'furniture':
            furniture_segments[sel] = segment
        elif label == 'door_or_wall':
            reclaim_to_walls = reclaim_to_walls + segment
        elif label == 'noise':
            classified_noise = classified_noise + segment
        else:
            reclaim_to_structural = reclaim_to_structural + segment

    n_reclaimed_to_walls = len(np.asarray(reclaim_to_walls.points))
    if n_reclaimed_to_walls > 0:
        walls_pcd = walls_pcd + reclaim_to_walls
        _dprint(f"  Merged {n_reclaimed_to_walls:,} points back to walls "
              f"({n_door_wall} clusters)")

    n_reclaimed_structural = len(np.asarray(reclaim_to_structural.points))
    if n_reclaimed_structural > 0:
        walls_pcd = walls_pcd + reclaim_to_structural
        _dprint(f"  Kept {n_reclaimed_structural:,} points as structural "
              f"({n_keep_structural} unclassified clusters)")

    n_classified_noise = len(np.asarray(classified_noise.points))
    _dprint(f"  Discarded {n_classified_noise:,} noise points "
          f"({n_noise_classified} clusters)")

    rest_furniture_only = o3d.geometry.PointCloud()
    for sel, segment in furniture_segments.items():
        rest_furniture_only = rest_furniture_only + segment

    n_furniture_points = len(np.asarray(rest_furniture_only.points))
    _dprint(f"  Furniture to remove: {n_furniture_points:,} points "
          f"({n_furniture} clusters)")

    classification_report_path = os.path.join(run_folder, f"{base_name}_classification.npy")
    np.save(classification_report_path, classification_results, allow_pickle=True)
    _dprint(f"  Saved: {classification_report_path}")

    noise_mask = labels < 0
    n_noise = np.sum(noise_mask)
    _ui("Handling noise")
    _dprint(f"  DBSCAN noise points (label -1): {n_noise:,}")
    _dprint(f"  Classification noise points:    {n_classified_noise:,}")

    if n_noise > 0:
        noise_cloud = rest.select_by_index(np.where(noise_mask)[0])
        noise_cloud = noise_cloud + classified_noise
        noise_cloud.paint_uniform_color([0, 0, 0])
    elif n_classified_noise > 0:
        noise_cloud = classified_noise
        noise_cloud.paint_uniform_color([0, 0, 0])
    else:
        noise_cloud = o3d.geometry.PointCloud()

    _ui("Result")

    clustered_rest_path = os.path.join(run_folder, f"{base_name}_rest_clustered.ply")
    o3d.io.write_point_cloud(clustered_rest_path, rest)

    if n_noise > 0:
        noise_path = os.path.join(run_folder, f"{base_name}_noise.ply")
        o3d.io.write_point_cloud(noise_path, noise_cloud)

    cleaned_walls_path = os.path.join(run_folder, f"{base_name}_walls_cleaned.ply")
    o3d.io.write_point_cloud(cleaned_walls_path, walls_pcd)

    labels_path = os.path.join(run_folder, f"{base_name}_cluster_labels.npy")
    np.save(labels_path, labels)

    full_scene_path = os.path.join(run_folder, f"{base_name}_full_segmented.ply")
    full_scene = floor_pcd + ceiling_pcd + walls_pcd + rest
    o3d.io.write_point_cloud(full_scene_path, full_scene)

    # ============================================================
    # PHASE 1: FURNITURE REMOVAL — CLASSIFICATION-AWARE
    # ============================================================

    _dprint("\n==== PHASE 1: FURNITURE REMOVAL (Classification-Aware) ====")

    structural_clean = floor_pcd + ceiling_pcd + walls_pcd

    n_floor = len(np.asarray(floor_pcd.points))
    n_ceiling = len(np.asarray(ceiling_pcd.points))
    n_walls = len(np.asarray(walls_pcd.points))
    n_structural_total = len(np.asarray(structural_clean.points))

    _dprint(f"  Floor points kept:      {n_floor:,}")
    _dprint(f"  Ceiling points kept:    {n_ceiling:,}")
    _dprint(f"  Walls points kept:      {n_walls:,} (includes {n_reclaimed_to_walls:,} reclaimed door/wall pts)")
    _dprint(f"  ─────────────────────────────────")
    _dprint(f"  Structural total:       {n_structural_total:,}")
    _dprint(f"  Furniture removed:      {n_furniture_points:,} ({n_furniture} clusters)")
    _dprint(f"  Noise discarded:        {n_classified_noise + n_noise:,}")
    _dprint(f"  Kept as structural:     {n_reclaimed_structural:,} ({n_keep_structural} unclassified clusters)")

    structural_clean_path = os.path.join(run_folder, f"{base_name}_structural_clean.ply")
    o3d.io.write_point_cloud(structural_clean_path, structural_clean)
    _dprint(f"\n  Saved: {structural_clean_path}")

    furniture_cloud = rest_furniture_only
    furniture_path = os.path.join(run_folder, f"{base_name}_furniture_removed.ply")
    o3d.io.write_point_cloud(furniture_path, furniture_cloud)
    _dprint(f"  Saved: {furniture_path}")

    if n_reclaimed_to_walls > 0:
        reclaimed_path = os.path.join(run_folder, f"{base_name}_reclaimed_doors_walls.ply")
        o3d.io.write_point_cloud(reclaimed_path, reclaim_to_walls)
        _dprint(f"  Saved: {reclaimed_path}")

    _dprint(f"\n  DONE — only classified furniture removed. Doors/walls preserved.")

    # ============================================================
    # PHASE 2: GAP FILLING — PLANE-BASED GRID INFILL
    # ============================================================

    _dprint("\n==== PHASE 2: GAP FILLING ====")

    struct_pts_sample = np.asarray(structural_clean.points)
    sample_n = min(5000, len(struct_pts_sample))
    sample_idx = np.random.choice(len(struct_pts_sample), sample_n, replace=False)
    tree_density = KDTree(struct_pts_sample[sample_idx])
    nn_dists, _ = tree_density.query(struct_pts_sample[sample_idx], k=2)
    GRID_RES = np.median(nn_dists[:, 1])
    _dprint(f"  Point density → grid resolution: {GRID_RES:.4f} m")

    all_fill_points = []
    all_fill_colors = []

    # --- Fill FLOOR gaps ---
    floor_pts = np.asarray(floor_pcd.points)
    if len(floor_pts) > 100:
        plane_model_f, _ = floor_pcd.segment_plane(
            distance_threshold=RANSAC_THRESHOLD * 2, ransac_n=3, num_iterations=1000
        )
        floor_normal = np.array(plane_model_f[:3])
        floor_fill = fill_plane_gaps(floor_pts, floor_normal, GRID_RES, closing_iters=3)
        if len(floor_fill) > 0:
            all_fill_points.append(floor_fill)
            all_fill_colors.append(np.tile(FLOOR_COLOR, (len(floor_fill), 1)))
        _dprint(f"  Floor:   {len(floor_fill):,} fill points generated")

        wall_pts_arr = np.asarray(walls_pcd.points)
        floor_extension = extend_floor_with_wall_boundary(
            floor_pts, wall_pts_arr, floor_normal, floor_pts.mean(axis=0),
            GRID_RES, VERTICAL_AXIS, oversample=2, closing_iters=5
        )
        if len(floor_extension) > 0:
            all_fill_points.append(floor_extension)
            all_fill_colors.append(np.tile(FLOOR_COLOR, (len(floor_extension), 1)))
        _dprint(f"  Floor:   {len(floor_extension):,} wall-boundary extension points generated")

        ceiling_pts_for_mask = np.asarray(ceiling_pcd.points)
        floor_plane_full = np.array(plane_model_f)
        floor_ceiling_fill = extend_floor_with_ceiling_mask(
            floor_pts, ceiling_pts_for_mask, floor_plane_full,
            GRID_RES, VERTICAL_AXIS, oversample=2, ceiling_closing_iters=3
        )
        if len(floor_ceiling_fill) > 0:
            all_fill_points.append(floor_ceiling_fill)
            all_fill_colors.append(np.tile(FLOOR_COLOR, (len(floor_ceiling_fill), 1)))
        _dprint(f"  Floor:   {len(floor_ceiling_fill):,} ceiling-mask fill points generated")
    else:
        _dprint("  Floor:   skipped (insufficient points)")

    # --- Fill CEILING gaps ---
    ceiling_pts = np.asarray(ceiling_pcd.points)
    if len(ceiling_pts) > 100:
        plane_model_c, _ = ceiling_pcd.segment_plane(
            distance_threshold=RANSAC_THRESHOLD * 2, ransac_n=3, num_iterations=1000
        )
        ceiling_normal = np.array(plane_model_c[:3])
        ceiling_fill = fill_plane_gaps(ceiling_pts, ceiling_normal, GRID_RES, closing_iters=3)
        if len(ceiling_fill) > 0:
            all_fill_points.append(ceiling_fill)
            all_fill_colors.append(np.tile(CEILING_COLOR, (len(ceiling_fill), 1)))
        _dprint(f"  Ceiling: {len(ceiling_fill):,} fill points generated")
    else:
        _dprint("  Ceiling: skipped (insufficient points)")

    # --- Fill WALL gaps ---
    wall_pts_all = np.asarray(walls_pcd.points)
    n_wall_fill_total = 0

    if len(wall_pts_all) > 200:
        remaining_wall = walls_pcd
        wall_idx = 0
        min_wall_pts = max(200, int(len(wall_pts_all) * 0.02))
        max_wall_planes = 20

        _dprint(f"  Walls:   extracting individual planes (min {min_wall_pts} pts each)...")

        while len(np.asarray(remaining_wall.points)) > min_wall_pts and wall_idx < max_wall_planes:
            try:
                wpm, w_inliers = remaining_wall.segment_plane(
                    distance_threshold=RANSAC_THRESHOLD * 2,
                    ransac_n=3, num_iterations=1000
                )
            except Exception:
                break

            if len(w_inliers) < min_wall_pts:
                break

            wall_segment = remaining_wall.select_by_index(w_inliers)
            remaining_wall = remaining_wall.select_by_index(w_inliers, invert=True)

            w_labels = np.array(wall_segment.cluster_dbscan(
                eps=DBSCAN_EPS * 0.8, min_points=10
            ))
            if w_labels.max() >= 0:
                unique_wl, counts_wl = np.unique(w_labels[w_labels >= 0], return_counts=True)
                best_wl = unique_wl[np.argmax(counts_wl)]
                best_mask = w_labels == best_wl

                non_best_pts = wall_segment.select_by_index(np.where(~best_mask)[0])
                remaining_wall = remaining_wall + non_best_pts
                wall_segment = wall_segment.select_by_index(np.where(best_mask)[0])

            wall_seg_pts = np.asarray(wall_segment.points)
            if len(wall_seg_pts) < min_wall_pts:
                wall_idx += 1
                continue

            wall_normal = np.array(wpm[:3])
            wall_fill = fill_plane_gaps(wall_seg_pts, wall_normal, GRID_RES, closing_iters=2)

            if len(wall_fill) > 0:
                all_fill_points.append(wall_fill)
                all_fill_colors.append(np.tile(WALL_COLOR, (len(wall_fill), 1)))
                n_wall_fill_total += len(wall_fill)
                _dprint(f"           Wall {wall_idx}: {len(wall_fill):,} fill points "
                      f"(from {len(wall_seg_pts):,} existing)")

            wall_idx += 1

        _dprint(f"  Walls:   {n_wall_fill_total:,} total fill points across {wall_idx} planes")
    else:
        _dprint("  Walls:   skipped (insufficient points)")

    # --- Combine, homogenize density, and save ---
    n_filled_total = 0

    if all_fill_points:
        fill_combined_pts = np.vstack(all_fill_points)
        fill_combined_colors = np.vstack(all_fill_colors)

        fill_pcd = o3d.geometry.PointCloud()
        fill_pcd.points = o3d.utility.Vector3dVector(fill_combined_pts)
        fill_pcd.colors = o3d.utility.Vector3dVector(fill_combined_colors)

        fill_only_path = os.path.join(run_folder, f"{base_name}_gap_fill_only.ply")
        o3d.io.write_point_cloud(fill_only_path, fill_pcd)

        n_fill_raw = len(fill_combined_pts)

        floor_pcd.paint_uniform_color(FLOOR_COLOR)
        ceiling_pcd.paint_uniform_color(CEILING_COLOR)
        walls_pcd.paint_uniform_color(WALL_COLOR)
        structural_clean_colored = floor_pcd + ceiling_pcd + walls_pcd

        structural_filled_raw = structural_clean_colored + fill_pcd
        n_before_voxel = len(np.asarray(structural_filled_raw.points))

        VOXEL_SIZE = GRID_RES * 0.9
        structural_filled = structural_filled_raw.voxel_down_sample(VOXEL_SIZE)

        n_after_voxel = len(np.asarray(structural_filled.points))
        n_filled_total = n_after_voxel

        filled_path = os.path.join(run_folder, f"{base_name}_structural_filled.ply")
        o3d.io.write_point_cloud(filled_path, structural_filled)

        _dprint(f"\n  ─────────────────────────────────")
        _dprint(f"  Original structural:  {n_structural_total:,} points")
        _dprint(f"  Gap fill generated:   {n_fill_raw:,} points (oversampled + jittered)")
        _dprint(f"  Merged total:         {n_before_voxel:,} points")
        _dprint(f"  After voxel homog.:   {n_after_voxel:,} points (voxel={VOXEL_SIZE:.4f}m)")
        _dprint(f"\n  Saved: {filled_path}")
        _dprint(f"  Saved: {fill_only_path}")
        _dprint(f"\n  DONE — gaps filled with plane-projected grid points.")
    else:
        structural_filled = structural_clean
        _dprint("\n  No gaps detected — structural cloud unchanged.")

    # ============================================================
    # VISUALIZATION (only when called standalone / visualize=True)
    # ============================================================

    if visualize:
        floor_pcd.paint_uniform_color([0.2, 0.8, 0.2])
        ceiling_pcd.paint_uniform_color([0.8, 0.8, 0.2])
        walls_pcd.paint_uniform_color([0.2, 0.4, 0.8])

        furniture_vis = rest_furniture_only
        furniture_vis.paint_uniform_color([0.8, 0.2, 0.2])  # red = will be removed

        reclaim_vis = reclaim_to_walls
        if len(np.asarray(reclaim_vis.points)) > 0:
            reclaim_vis.paint_uniform_color([1.0, 0.5, 0.0])  # orange = reclaimed as wall

        vis_list = [floor_pcd, ceiling_pcd, walls_pcd, furniture_vis]
        if len(np.asarray(reclaim_vis.points)) > 0:
            vis_list.append(reclaim_vis)

        o3d.visualization.draw_geometries(
            vis_list,
            window_name="Classification: Green=floor, Yellow=ceiling, Blue=walls(+doors), Red=furniture, Orange=reclaimed"
        )

        floor_pcd.paint_uniform_color([0.2, 0.8, 0.2])
        ceiling_pcd.paint_uniform_color([0.8, 0.8, 0.2])
        walls_pcd.paint_uniform_color([0.2, 0.4, 0.8])

        o3d.visualization.draw_geometries(
            [floor_pcd, ceiling_pcd, walls_pcd],
            window_name="Phase 1: Structural Only — Classified Furniture Removed"
        )

        o3d.visualization.draw_geometries(
            [structural_filled],
            window_name="Phase 2: Structural — Gaps Filled"
        )

    return {
        'run_folder':   run_folder,
        'base_name':    base_name,
        'n_structural': n_structural_total,
        'n_furniture':  n_furniture_points,
        'n_fill':       n_filled_total,
    }


def visualize_clustering_result(run_folder: str, base_name: str) -> None:
    """Open the three Open3D inspection windows for a completed clustering run.

    Reads the PLY files ``run_clustering`` writes and shows the same three
    windows the old in-line ``visualize=True`` path showed. Factored out so
    the orchestrator can open the windows *after* its live reporter stage
    has finished — a blocking Open3D window inside the stage would pause
    the spinner indefinitely while the user inspects.
    """
    def _load(name: str) -> o3d.geometry.PointCloud:
        path = os.path.join(run_folder, f"{base_name}_{name}.ply")
        if os.path.isfile(path):
            return o3d.io.read_point_cloud(path)
        return o3d.geometry.PointCloud()

    floor_pcd = _load("floor")
    ceiling_pcd = _load("ceiling")
    walls_pcd = _load("walls_cleaned")
    furniture_vis = _load("furniture_removed")
    reclaim_vis = _load("reclaimed_doors_walls")
    structural_filled = _load("structural_filled")

    floor_pcd.paint_uniform_color([0.2, 0.8, 0.2])
    ceiling_pcd.paint_uniform_color([0.8, 0.8, 0.2])
    walls_pcd.paint_uniform_color([0.2, 0.4, 0.8])
    if len(np.asarray(furniture_vis.points)) > 0:
        furniture_vis.paint_uniform_color([0.8, 0.2, 0.2])
    if len(np.asarray(reclaim_vis.points)) > 0:
        reclaim_vis.paint_uniform_color([1.0, 0.5, 0.0])

    vis_list = [floor_pcd, ceiling_pcd, walls_pcd, furniture_vis]
    if len(np.asarray(reclaim_vis.points)) > 0:
        vis_list.append(reclaim_vis)

    o3d.visualization.draw_geometries(
        vis_list,
        window_name="Classification: Green=floor, Yellow=ceiling, Blue=walls(+doors), Red=furniture, Orange=reclaimed",
    )
    o3d.visualization.draw_geometries(
        [floor_pcd, ceiling_pcd, walls_pcd],
        window_name="Phase 1: Structural Only — Classified Furniture Removed",
    )
    if len(np.asarray(structural_filled.points)) > 0:
        o3d.visualization.draw_geometries(
            [structural_filled],
            window_name="Phase 2: Structural — Gaps Filled",
        )


# ── Standalone entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    _run_folder = r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542\karolinger\karolinger\Run_2026-05-01_10-25-53"
    _base_name = "karolinger"
    run_clustering(_run_folder, _base_name, visualize=True)
