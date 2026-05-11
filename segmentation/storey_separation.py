"""
3D Voxel-Based Storey Separation
=================================
Detects storeys using two complementary strategies:

1. **3D empty-space connectivity** — Floor/ceiling slabs block vertical
   connectivity in a voxel grid, producing natural storey boundaries.
   Works for sealed-box geometries (e.g. synthetic data, watertight meshes).

2. **2D horizontal coverage profile** (fallback) — For real-world scans
   where stairwells, atriums, and scanning gaps break slab continuity.
   Computes horizontal occupancy at each height layer; slabs show up as
   peaks of high coverage.  Split heights are placed at coverage valleys
   between slab pairs separated by >= min_storey_height.

Based on Nikoohemat (ISPRS 2020) and VOX2BIM+ (2023) approaches.
"""

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree


def detect_axes(points):
    """
    Automaticallyb detect vertical and horizontal axes from point cloud extent.
    Returns (vertical_axis_index, horizontal_axes_indices, axis_name).
    """
    ranges = {
        'X': points[:, 0].max() - points[:, 0].min(),
        'Y': points[:, 1].max() - points[:, 1].min(),
        'Z': points[:, 2].max() - points[:, 2].min()
    }
    min_range_axis = min(ranges, key=ranges.get)
    vertical_axis = {'X': 0, 'Y': 1, 'Z': 2}[min_range_axis]
    horiz_axes = [i for i in range(3) if i != vertical_axis]
    return vertical_axis, horiz_axes, min_range_axis


def estimate_point_spacing(points, sample_size=5000):
    """
    Estimate mean nearest-neighbor distance from a sample of the point cloud.
    """
    n = len(points)
    if n < 2:
        return 0.05

    sample_n = min(sample_size, n)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(n, sample_n, replace=False)
    sample_pts = points[sample_idx]

    tree = cKDTree(points)
    dists, _ = tree.query(sample_pts, k=2)
    mean_nn = float(np.mean(dists[:, 1]))
    return mean_nn


def voxelize_point_cloud(points, voxel_size):
    """
    Create a 3D boolean occupancy grid from a point cloud.

    Returns:
        occupied_grid: 3D bool ndarray
        grid_origin: (3,) ndarray — world coords of voxel [0,0,0]
        grid_shape: tuple of ints
    """
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)

    grid_shape = np.ceil((bbox_max - bbox_min) / voxel_size).astype(int) + 1
    grid_shape = np.maximum(grid_shape, 1)

    # Memory safety: auto-increase voxel_size if grid is too large
    total_voxels = int(np.prod(grid_shape))
    original_voxel_size = voxel_size
    while total_voxels > 500_000_000:
        voxel_size *= 2.0
        grid_shape = np.ceil((bbox_max - bbox_min) / voxel_size).astype(int) + 1
        grid_shape = np.maximum(grid_shape, 1)
        total_voxels = int(np.prod(grid_shape))

    if voxel_size != original_voxel_size:
        print(f"  WARNING: voxel_size auto-increased to {voxel_size:.3f}m "
              f"(grid would exceed 500M voxels at {original_voxel_size:.3f}m)")

    occupied = np.zeros(tuple(grid_shape), dtype=bool)

    indices = np.floor((points - bbox_min) / voxel_size).astype(int)
    for dim in range(3):
        indices[:, dim] = np.clip(indices[:, dim], 0, grid_shape[dim] - 1)

    occupied[indices[:, 0], indices[:, 1], indices[:, 2]] = True

    return occupied, bbox_min, tuple(grid_shape)


def extract_empty_space_components(occupied_grid, min_component_voxels,
                                   slab_dilation_voxels=1):
    """
    Find connected components of empty space in the voxel grid.
    Uses 26-conn dilation (to seal diagonal gaps) + 6-conn labeling.
    """
    if slab_dilation_voxels > 0:
        struct_dilate = ndimage.generate_binary_structure(3, 3)  # 26-conn
        dilated = ndimage.binary_dilation(
            occupied_grid, structure=struct_dilate,
            iterations=slab_dilation_voxels)
    else:
        dilated = occupied_grid

    empty_grid = ~dilated

    struct_6conn = ndimage.generate_binary_structure(3, 1)
    labeled, n_raw = ndimage.label(empty_grid, structure=struct_6conn)

    if n_raw == 0:
        return labeled, 0

    component_sizes = ndimage.sum(empty_grid, labeled, range(1, n_raw + 1))
    valid_ids = []
    for i, size in enumerate(component_sizes, start=1):
        if size >= min_component_voxels:
            valid_ids.append(i)

    new_labeled = np.zeros_like(labeled)
    for new_id, old_id in enumerate(valid_ids, start=1):
        new_labeled[labeled == old_id] = new_id

    return new_labeled, len(valid_ids)


def group_components_into_storeys(labeled_grid, n_components, vertical_axis,
                                  grid_origin, voxel_size, min_storey_height):
    """
    Group empty-space components into storeys based on vertical position.
    """
    if n_components == 0:
        return []

    component_info = []
    for comp_id in range(1, n_components + 1):
        voxel_coords = np.argwhere(labeled_grid == comp_id)
        if len(voxel_coords) == 0:
            continue

        vert_world = voxel_coords[:, vertical_axis] * voxel_size + grid_origin[vertical_axis]
        centroid_v = float(np.mean(vert_world))
        height_min_v = float(np.min(vert_world))
        height_max_v = float(np.max(vert_world)) + voxel_size

        component_info.append({
            'id': comp_id,
            'centroid': centroid_v,
            'height_min': height_min_v,
            'height_max': height_max_v,
            'n_voxels': len(voxel_coords)
        })

    if not component_info:
        return []

    component_info.sort(key=lambda c: c['centroid'])

    storeys = []
    current_group = [component_info[0]]

    for i in range(1, len(component_info)):
        prev_centroid = current_group[-1]['centroid']
        if component_info[i]['centroid'] - prev_centroid < min_storey_height:
            current_group.append(component_info[i])
        else:
            storeys.append(current_group)
            current_group = [component_info[i]]

    storeys.append(current_group)

    storey_bounds = []
    for group in storeys:
        storey_bounds.append({
            'components': [c['id'] for c in group],
            'centroid': float(np.mean([c['centroid'] for c in group])),
            'height_min': min(c['height_min'] for c in group),
            'height_max': max(c['height_max'] for c in group),
        })

    return storey_bounds


# ─────────────────────────────────────────────────────────────────────
# HEIGHT PROFILE — point density along the vertical axis
# ─────────────────────────────────────────────────────────────────────

def compute_height_profile(points, vertical_axis, bin_size):
    """
    Compute a point-density histogram along the vertical axis.

    For each height bin, counts the number of points.  The result is
    normalised to [0, 1] by dividing by the max count.  Peaks correspond
    to horizontal surfaces (slabs) because they concentrate many points
    in a thin height range.

    Computed directly from points — no 3D grid needed — so it works
    regardless of bounding-box size or voxel resolution.

    Returns:
        profile: 1D ndarray (n_bins,), values in [0, 1]
        origin_v: float — world height of the first bin
    """
    heights = points[:, vertical_axis]
    h_min = float(heights.min())
    h_max = float(heights.max())
    n_bins = int(np.ceil((h_max - h_min) / bin_size)) + 1

    bin_indices = np.floor((heights - h_min) / bin_size).astype(int)
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    counts = np.bincount(bin_indices, minlength=n_bins).astype(float)

    max_count = counts.max()
    if max_count > 0:
        counts /= max_count

    return counts, h_min


def detect_slabs_from_profile(profile, bin_size, min_storey_height,
                              min_slab_separation, origin_v,
                              smooth_sigma_m=0.15,
                              min_peak_ratio=0.15):
    """
    Find storey split heights from a vertical height profile.

    Slabs appear as peaks of high point density.  Nearby peaks are
    clustered into slab groups.  Gaps between slab groups are classified as
    either "room" (>= min_storey_height) or "slab-pair" (too short).

    A slab group is an **intermediate slab** if it has room-height gaps on
    BOTH sides — it separates two storeys.  The split height is placed at
    the coverage minimum within the slab (between top/bottom surfaces).

    Returns:
        split_heights: list of world-coordinate heights to split at
                       (empty list = single storey)
    """
    n = len(profile)
    if n < 3:
        return []

    # Smooth the profile to suppress noise
    smooth_sigma = max(1, smooth_sigma_m / bin_size)
    smoothed = ndimage.gaussian_filter1d(profile, sigma=smooth_sigma)

    # World heights for each bin
    layer_heights = np.arange(n) * bin_size + origin_v

    # Peak detection
    max_val = smoothed.max()
    if max_val < 1e-9:
        return []

    min_peak_height = max_val * min_peak_ratio
    min_peak_dist = max(1, int(min_slab_separation / bin_size))

    peaks, properties = find_peaks(
        smoothed,
        height=min_peak_height,
        distance=min_peak_dist,
        prominence=min_peak_height * 0.3
    )

    if len(peaks) < 2:
        return []

    peak_heights = layer_heights[peaks]
    peak_values = smoothed[peaks]

    print(f"  Coverage peaks: {len(peaks)}")
    for i, (h, v) in enumerate(zip(peak_heights, peak_values)):
        print(f"    Peak {i + 1}: {h:.3f}m (coverage={v:.3f})")

    # Cluster peaks using min_storey_height as the merge distance.
    # Compare each new peak to the FIRST element of the current group
    # (not the last) to prevent chaining — where individually-close peaks
    # spanning multiple storeys get merged into one giant cluster.
    cluster_dist = min_storey_height
    slab_groups = []
    current = [0]  # indices into peaks array
    for i in range(1, len(peaks)):
        if peak_heights[i] - peak_heights[current[0]] < cluster_dist:
            current.append(i)
        else:
            slab_groups.append(current)
            current = [i]
    slab_groups.append(current)

    slab_centers = []
    slab_ranges = []  # (z_lo_idx, z_hi_idx) in the voxel grid
    for group in slab_groups:
        weights = peak_values[group]
        center = np.average(peak_heights[group], weights=weights)
        slab_centers.append(center)
        # Track the voxel index range of the slab group
        slab_ranges.append((peaks[group[0]], peaks[group[-1]]))

    print(f"  Slab clusters: {len(slab_centers)}")
    for i, h in enumerate(slab_centers):
        lo_h = peak_heights[slab_groups[i][0]]
        hi_h = peak_heights[slab_groups[i][-1]]
        n_peaks = len(slab_groups[i])
        print(f"    Slab {i + 1}: center={h:.3f}m "
              f"({n_peaks} peaks, {lo_h:.3f}–{hi_h:.3f}m)")

    if len(slab_centers) < 2:
        return []

    # Include building envelope boundaries as implicit slab positions
    height_min = layer_heights[0]
    height_max = layer_heights[-1] + bin_size

    extended_centers = list(slab_centers)
    extended_ranges = list(slab_ranges)
    if slab_centers[0] - height_min >= min_storey_height * 0.5:
        extended_centers.insert(0, height_min)
        extended_ranges.insert(0, (0, 0))
        print(f"    Added envelope floor at {height_min:.3f}m")
    if height_max - slab_centers[-1] >= min_storey_height * 0.5:
        extended_centers.append(height_max)
        extended_ranges.append((n - 1, n - 1))
        print(f"    Added envelope roof at {height_max:.3f}m")

    if len(extended_centers) < 3:
        print(f"  Only {len(extended_centers)} boundaries "
              f"(need >=3 for multi-storey)")
        return []

    # Classify gaps between slab clusters
    gaps = []
    for i in range(len(extended_centers) - 1):
        gap = extended_centers[i + 1] - extended_centers[i]
        is_room = gap >= min_storey_height
        gaps.append(is_room)
        label = "room" if is_room else "slab-pair"
        print(f"    Gap {i + 1}: {gap:.2f}m ({label})")

    # An intermediate slab with room-height gaps on BOTH sides is a
    # storey separator.  The split goes THROUGH the slab — at the
    # coverage minimum between its top and bottom surfaces (for multi-
    # peak slabs) or at the peak position (for single-peak slabs).
    split_heights = []
    for i in range(1, len(extended_centers) - 1):
        gap_below = gaps[i - 1]
        gap_above = gaps[i]
        if gap_below and gap_above:
            slab_lo = extended_ranges[i][0]  # first peak voxel index
            slab_hi = extended_ranges[i][1]  # last peak voxel index

            if slab_hi > slab_lo:
                # Multi-peak slab: find coverage valley between surfaces
                gap_region = smoothed[slab_lo:slab_hi + 1]
                min_idx = np.argmin(gap_region) + slab_lo
                split_h = layer_heights[min_idx]
            else:
                # Single-peak slab: split at the peak position
                split_h = extended_centers[i]

            split_heights.append(split_h)
            print(f"    SPLIT at {split_h:.3f}m "
                  f"(through slab {i})")

    return split_heights


def assign_points_to_storeys(points, pcd, storey_bounds, vertical_axis):
    """
    Assign each point to exactly one storey using hard boundaries.

    Boundaries are placed at the midpoint between adjacent storey groups
    (cutting through the slab). No point duplication.

    Returns list of dicts: storey_index, height_min, height_max, pcd
    """
    heights = points[:, vertical_axis]
    global_min = float(heights.min())
    global_max = float(heights.max())

    n = len(storey_bounds)

    cuts = []
    for i in range(n - 1):
        midpoint = (storey_bounds[i]['height_max'] + storey_bounds[i + 1]['height_min']) / 2.0
        cuts.append(midpoint)

    result = []
    for i in range(n):
        if i == 0:
            h_min = global_min - 0.01
        else:
            h_min = cuts[i - 1]

        if i == n - 1:
            h_max = global_max + 0.01
        else:
            h_max = cuts[i]

        mask = (heights >= h_min) & (heights < h_max) if i < n - 1 else (heights >= h_min) & (heights <= h_max)
        storey_pcd = pcd.select_by_index(np.where(mask)[0].tolist())

        result.append({
            'storey_index': i + 1,
            'height_min': h_min,
            'height_max': h_max,
            'pcd': storey_pcd
        })
        print(f"    Storey {i + 1}: {h_min:.3f}–{h_max:.3f}m "
              f"({len(storey_pcd.points):,} pts)")

    return result


def assign_points_from_splits(points, pcd, split_heights, vertical_axis):
    """
    Assign points to storeys using explicit split heights as hard boundaries.
    """
    heights = points[:, vertical_axis]
    global_min = float(heights.min())
    global_max = float(heights.max())
    n_storeys = len(split_heights) + 1

    result = []
    for i in range(n_storeys):
        if i == 0:
            h_min = global_min - 0.01
        else:
            h_min = split_heights[i - 1]

        if i == n_storeys - 1:
            h_max = global_max + 0.01
        else:
            h_max = split_heights[i]

        if i < n_storeys - 1:
            mask = (heights >= h_min) & (heights < h_max)
        else:
            mask = (heights >= h_min) & (heights <= h_max)

        storey_pcd = pcd.select_by_index(np.where(mask)[0].tolist())

        result.append({
            'storey_index': i + 1,
            'height_min': h_min,
            'height_max': h_max,
            'pcd': storey_pcd
        })
        print(f"    Storey {i + 1}: {h_min:.3f}–{h_max:.3f}m "
              f"({len(storey_pcd.points):,} pts)")

    return result


def detect_storeys_voxel(pcd, cfg=None):
    """
    Main entry point: detect storeys using 3D voxel analysis.

    Strategy:
      1. Try 3D empty-space connectivity (works for sealed geometries).
      2. If that finds only 1 component (real scans with stairwells/gaps),
         fall back to 2D horizontal coverage profile analysis.

    Returns:
        list of dict with keys: storey_index, height_min, height_max, pcd
    """
    points = np.asarray(pcd.points)
    n_total = len(points)

    vertical_axis, horiz_axes, axis_name = detect_axes(points)

    heights = points[:, vertical_axis]
    height_min, height_max = float(heights.min()), float(heights.max())
    height_range = height_max - height_min

    print(f"\n{'=' * 65}")
    print(f"  STOREY DETECTION (3D voxel method)")
    print(f"{'=' * 65}")
    print(f"  Height: {height_min:.3f} to {height_max:.3f} ({height_range:.3f}m)")
    print(f"  Vertical axis: {axis_name}")
    print(f"  Points: {n_total:,}")

    # Get config values (with defaults)
    if cfg is not None:
        voxel_size_cfg = getattr(cfg, 'voxel_size_storey', 0.05)
        min_storey_height = getattr(cfg, 'min_storey_height', 1.8)
        slab_dilation = getattr(cfg, 'slab_dilation_voxels', 1)
        min_volume = getattr(cfg, 'min_empty_component_volume_m3', 5.0)
        min_slab_sep = getattr(cfg, 'min_slab_separation', 0.30)
    else:
        voxel_size_cfg = 0.05
        min_storey_height = 1.8
        slab_dilation = 1
        min_volume = 5.0
        min_slab_sep = 0.30

    # Adaptive voxel size based on point spacing
    mean_spacing = estimate_point_spacing(points)
    print(f"  Mean point spacing: {mean_spacing:.4f}m")

    voxel_size_adaptive = mean_spacing * 1.5
    voxel_size = max(voxel_size_cfg, min(voxel_size_adaptive, min_slab_sep))

    # Auto-increase dilation if points are far apart relative to voxel size
    spacing_in_voxels = mean_spacing / voxel_size
    if spacing_in_voxels > 1.5:
        slab_dilation = max(slab_dilation, int(np.ceil(spacing_in_voxels)))
        print(f"  Dilation auto-increased to {slab_dilation} iterations "
              f"(point gap = {spacing_in_voxels:.1f} voxels)")

    if voxel_size > voxel_size_cfg:
        print(f"  Voxel size: {voxel_size:.4f}m (auto-increased from "
              f"{voxel_size_cfg}m to match point density)")
    else:
        print(f"  Voxel size: {voxel_size}m")

    voxel_volume = voxel_size ** 3
    min_component_voxels = max(1, int(min_volume / voxel_volume))
    print(f"  Min component: {min_component_voxels} voxels ({min_volume} m³)")

    # Step 1: Voxelize
    occupied, grid_origin, grid_shape = voxelize_point_cloud(points, voxel_size)
    n_occupied = int(np.sum(occupied))
    print(f"  Grid: {grid_shape[0]}x{grid_shape[1]}x{grid_shape[2]} "
          f"({n_occupied:,} occupied voxels)")

    # Step 2: Try 3D empty-space connectivity
    labeled, n_components = extract_empty_space_components(
        occupied, min_component_voxels, slab_dilation)
    print(f"  Empty-space components: {n_components}")

    n_storeys_3d = 0
    storey_groups_3d = []
    if n_components >= 2:
        storey_groups_3d = group_components_into_storeys(
            labeled, n_components, vertical_axis,
            grid_origin, voxel_size, min_storey_height)
        n_storeys_3d = len(storey_groups_3d)
        if n_storeys_3d >= 2:
            print(f"  3D connectivity: {n_storeys_3d} storey groups")
            for i, sg in enumerate(storey_groups_3d):
                print(f"    Group {i + 1}: centroid={sg['centroid']:.3f}m, "
                      f"range={sg['height_min']:.3f}–{sg['height_max']:.3f}m, "
                      f"components={sg['components']}")

    # Step 3: Always run height-profile analysis (point density per height bin).
    # Computed directly from points — independent of 3D grid resolution.
    profile_bin = voxel_size_cfg  # fine resolution regardless of grid coarsening
    print(f"\n  Running height profile analysis (bin={profile_bin}m)...")
    profile, profile_origin = compute_height_profile(
        points, vertical_axis, profile_bin)

    split_heights = detect_slabs_from_profile(
        profile, profile_bin, min_storey_height, min_slab_sep,
        profile_origin)

    n_storeys_cov = len(split_heights) + 1 if split_heights else 1

    # Use whichever method found more storeys
    if n_storeys_3d >= 2 and n_storeys_3d >= n_storeys_cov:
        print(f"\n  RESULT: {n_storeys_3d}-storey building (3D connectivity)")
        return assign_points_to_storeys(
            points, pcd, storey_groups_3d, vertical_axis)

    if split_heights:
        print(f"\n  RESULT: {n_storeys_cov}-storey building (height profile)")
        return assign_points_from_splits(
            points, pcd, sorted(split_heights), vertical_axis)

    print(f"\n  RESULT: Single-storey")
    return [{'storey_index': 1, 'height_min': height_min,
             'height_max': height_max, 'pcd': pcd}]


def build_storeys_from_hard_splits(pcd, split_heights):
    """
    Build storey subsets from explicit split heights using hard boundaries.
    No overlap — each point belongs to exactly one storey.
    """
    points = np.asarray(pcd.points)
    vertical_axis, _, _ = detect_axes(points)

    n_storeys = len(split_heights) + 1
    print(f"  Building {n_storeys} storeys from hard splits: "
          f"{', '.join(f'{h:.3f}m' for h in split_heights)}")

    return assign_points_from_splits(points, pcd, split_heights, vertical_axis)
