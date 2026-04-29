"""
file_loader.py — Centralized Point Cloud Ingestion
===================================================
Unified loader that reads various point cloud formats directly into
an in-memory open3d.geometry.PointCloud object.

Supported formats: 
  .ply         — via Open3D native reader
  .las / .laz  — via laspy (install: pip install laspy[lazrs])
  .lcc         — XGRIDS Lixel Cyber Color (Gaussian Splatting scans) 
                 Reads splat centroids + opacity + SH color from data.bin.
                 Supports LOD selection (0 = full res, higher = faster).

Usage:
    from file_loader import load_point_cloud
    pcd = load_point_cloud("scan.las")
    pcd = load_point_cloud("scan_folder/scene.lcc")          # LOD 0 (default)
    pcd = load_point_cloud("scan_folder/scene.lcc", lod=2)   # coarser LOD

    # For Gaussian-specific preprocessing (returns opacity + flatness too):
    from file_loader import load_gaussian_cloud
    pcd, opacities, flatness = load_gaussian_cloud("scan_folder/scene.lcc")
"""

import os
import numpy as np
import open3d as o3d


# ════════════════════════════════════════════════════════════════
#  CONSTANTS
# ════════════════════════════════════════════════════════════════

BYTES_PER_SPLAT = 32
C0_SH = 0.28209479177387814  # SH band-0 coefficient


# ════════════════════════════════════════════════════════════════
#  FORMAT-SPECIFIC LOADERS
# ════════════════════════════════════════════════════════════════

def load_ply(file_path: str) -> o3d.geometry.PointCloud:
    """Load a .ply file using Open3D's native reader."""
    pcd = o3d.io.read_point_cloud(file_path)
    if len(pcd.points) == 0:
        raise ValueError(f"PLY file is empty or unreadable: {file_path}")
    return pcd


def load_las(file_path: str) -> o3d.geometry.PointCloud:
    """
    Load a .las or .laz file via laspy.
    Extracts XYZ coordinates (scaled) and RGB colors (if present)
    directly into NumPy arrays, then wraps them in an Open3D PointCloud.

    Requirements:
      pip install laspy[lazrs]
    """
    try:
        import laspy
    except ImportError:
        raise ImportError(
            "laspy is required to read .las/.laz files.\n"
            "Install it with:  pip install laspy[lazrs]"
        )

    las = laspy.read(file_path)

    # ── XYZ ──
    points = np.vstack((las.x, las.y, las.z)).T

    if len(points) == 0:
        raise ValueError(f"LAS file contains no points: {file_path}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # ── RGB (optional) ──
    try:
        red = las.red
        green = las.green
        blue = las.blue

        colors = np.vstack((red, green, blue)).T.astype(np.float64)

        if colors.max() > 255:
            colors /= 65535.0
        elif colors.max() > 1.0:
            colors /= 255.0

        pcd.colors = o3d.utility.Vector3dVector(colors)
        print(f"  RGB colors loaded from LAS file.")

    except (AttributeError, Exception):
        print(f"  No RGB data found in LAS file (intensity-only scan).")

    print(f"  LAS point format:  {las.header.point_format.id}")
    print(f"  LAS version:       {las.header.version}")
    print(f"  Scale factors:     {las.header.scales}")
    print(f"  Offsets:           {las.header.offsets}")

    return pcd


def load_las_streaming(
    file_path: str,
    voxel_size: float,
    chunk_size: int = 2_000_000,
) -> o3d.geometry.PointCloud:
    """Chunked-read a .las/.laz, voxel-downsampling each chunk on the fly.

    Peak memory is O(chunk_size) instead of O(N). For a 30M-point .laz
    that's ~50MB peak vs. ~700MB for `laspy.read()` + np.vstack.

    Color is intentionally not loaded — it doubles peak memory and the
    pipeline doesn't use it after preprocessing.
    """
    try:
        import laspy
    except ImportError:
        raise ImportError(
            "laspy is required for .las/.laz files. "
            "Install: pip install laspy[lazrs]"
        )

    accumulated = o3d.geometry.PointCloud()
    n_total = 0

    with laspy.open(file_path) as reader:
        header = reader.header
        n_total_file = header.point_count
        print(f"  LAS streaming load: {n_total_file:,} points, "
              f"chunk_size={chunk_size:,}, voxel={voxel_size:.4f}")

        for chunk in reader.chunk_iterator(chunk_size):
            xyz = np.column_stack([chunk.x, chunk.y, chunk.z]).astype(np.float64)
            if len(xyz) == 0:
                continue

            chunk_pcd = o3d.geometry.PointCloud()
            chunk_pcd.points = o3d.utility.Vector3dVector(xyz)
            del xyz
            chunk_pcd = chunk_pcd.voxel_down_sample(voxel_size=voxel_size)

            accumulated += chunk_pcd
            n_total += len(chunk_pcd.points)
            del chunk_pcd

    # Final dedupe pass — chunk boundaries can leave duplicate voxels.
    accumulated = accumulated.voxel_down_sample(voxel_size=voxel_size)
    print(f"  Streaming downsample: {n_total_file:,} → "
          f"{len(accumulated.points):,} (chunked at {voxel_size:.4f}m)")
    return accumulated


def _decode_sh_color(sh_bytes: np.ndarray) -> np.ndarray:
    """
    Decode SH DC coefficients (uint8) to RGB colors (float64, 0-1).

    LCC stores the base color as 3 uint8 values encoding the DC (zeroth-order)
    spherical harmonics coefficient. The decoding applies the SH basis constant
    C0, adds the 0.5 bias, then passes through a sigmoid to map to [0, 1].
    """
    SH_MIN, SH_MAX = -2.0, 6.0
    sh_dc = sh_bytes.astype(np.float64) / 255.0 * (SH_MAX - SH_MIN) + SH_MIN

    x = sh_dc * C0_SH + 0.5
    colors = 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    return colors


# ════════════════════════════════════════════════════════════════
#  GAUSSIAN SPLAT GEOMETRY DECODE (Scale + Rotation → Normals)
# ════════════════════════════════════════════════════════════════

def _decode_compressed_quaternions(enc: np.ndarray) -> np.ndarray:
    """
    Decode packed uint32 quaternions using smallest-three encoding.

    Ported from the XGRIDS LCC white paper GPU shader pseudocode.
    Each uint32 packs: 3 × 10-bit components + 2-bit index identifying
    which quaternion component was dropped (the largest one).
    """
    QLUT = np.array([3,0,1,2, 0,3,1,2, 0,1,3,2, 0,1,2,3], dtype=np.int32)
    SQRT2 = 1.414213562373095
    RSQRT2 = 0.7071067811865475

    # Extract packed fields
    px = (enc & 1023) / 1023.0
    py = ((enc >> 10) & 1023) / 1023.0
    pz = ((enc >> 20) & 1023) / 1023.0
    idx = np.round(((enc >> 30) & 3) / 3.0 * 3.0).astype(np.int32)

    # Map [0,1] → [-1/√2, 1/√2]
    qx = px * SQRT2 - RSQRT2
    qy = py * SQRT2 - RSQRT2
    qz = pz * SQRT2 - RSQRT2

    # Reconstruct the dropped (largest) component
    sum_sq = np.clip(qx*qx + qy*qy + qz*qz, 0.0, 1.0)
    qw = np.sqrt(1.0 - sum_sq)

    # Reorder: QLUT[idx*4 + j] tells which slot each raw component goes to
    q_raw = np.column_stack([qx, qy, qz, qw])       # (N, 4)
    result = np.empty_like(q_raw)
    n = len(q_raw)
    arange_n = np.arange(n)
    for j in range(4):
        col_indices = QLUT[idx * 4 + j]
        result[:, j] = q_raw[arange_n, col_indices]

    return result  # (N, 4) quaternions [x, y, z, w]


def _quaternions_to_rotation_matrices(quats: np.ndarray) -> np.ndarray:
    """Convert (N, 4) quaternions [x, y, z, w] → (N, 3, 3) rotation matrices."""
    x, y, z, w = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

    R = np.empty((len(quats), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2*(y*y + z*z)
    R[:, 0, 1] = 2*(x*y - z*w)
    R[:, 0, 2] = 2*(x*z + y*w)
    R[:, 1, 0] = 2*(x*y + z*w)
    R[:, 1, 1] = 1 - 2*(x*x + z*z)
    R[:, 1, 2] = 2*(y*z - x*w)
    R[:, 2, 0] = 2*(x*z - y*w)
    R[:, 2, 1] = 2*(y*z + x*w)
    R[:, 2, 2] = 1 - 2*(x*x + y*y)

    return R


def _derive_normals_from_splat_geometry(
    scales: np.ndarray, quats: np.ndarray,
) -> np.ndarray:
    """
    Derive surface normals from Gaussian splat scale + rotation.

    Each Gaussian is an oriented ellipsoid. The thinnest axis (smallest
    scale) points perpendicular to the surface the splat was trained to
    represent. That direction IS the surface normal.

    Parameters
    ----------
    scales : (N, 3) float64 — decoded real-world scale per axis
    quats  : (N, 4) float64 — decoded quaternions [x, y, z, w]

    Returns
    -------
    (N, 3) float64 — unit surface normals
    """
    R = _quaternions_to_rotation_matrices(quats)   # (N, 3, 3)
    min_axis = np.argmin(scales, axis=1)            # (N,) — 0, 1, or 2

    # Extract the column of R corresponding to the smallest scale
    normals = R[np.arange(len(R)), :, min_axis]     # (N, 3)

    # Ensure unit length
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / (norms + 1e-12)

    return normals


def load_lcc(file_path: str, lod: int = None) -> o3d.geometry.PointCloud:
    """
    Load a .lcc (XGRIDS Lixel Cyber Color) Gaussian Splatting scan.

    Now extracts:
      - XYZ positions (float32 → float64)
      - SH-decoded RGB colors (stored in pcd.colors)
      - Opacity and flatness are decoded but NOT returned
        (use load_gaussian_cloud() if you need them)

    Parameters
    ----------
    file_path : str
        Path to the .lcc file inside the scan folder.
    lod : int or None, optional
        None (default) = combine ALL LODs (no points lost).
        0 = full resolution LOD only.
        1, 2, ... = progressively coarser single LODs.
    """
    pcd, _, _ = _load_lcc_internal(file_path, lod=lod, extract_opacity=False)
    return pcd


def load_gaussian_cloud(file_path: str, lod: int = None) -> tuple:
    """
    Load a .lcc Gaussian scan and return the point cloud, opacity, and flatness.

    This is the entry point for the Gaussian preprocessing pipeline.
    Opacity is needed to filter transparent volumetric filler; flatness
    (min-scale / max-scale per splat) feeds the adaptive normal-refinement
    loop in GaussianPreprocessingStrategy.

    Parameters
    ----------
    file_path : str
        Path to the .lcc file inside the scan folder.
    lod : int or None, optional
        Level of detail to load.
        None (default) = combine ALL LODs (no points lost).
        0 = full resolution LOD only.
        1, 2, ... = progressively coarser single LODs.

    Returns
    -------
    tuple of (open3d.geometry.PointCloud, np.ndarray, np.ndarray or None)
        pcd : Point cloud with positions, SH-decoded colors, and splat normals
        opacities : (N,) float64 array, range [0, 1]
        flatness  : (N,) float64 array in [0, 1] — ratio of smallest to
                    largest Gaussian scale axis. 0 = perfect pancake /
                    surface-aligned splat; 1 = sphere / noise. None if the
                    scale attribute could not be decoded.
    """
    return _load_lcc_internal(file_path, lod=lod, extract_opacity=True)


def _load_lcc_internal(
    file_path: str,
    lod: int = None,
    extract_opacity: bool = False,
) -> tuple:
    """
    Internal LCC loader that handles both standard and Gaussian-aware loading.

    Parameters
    ----------
    lod : int or None
        None = combine ALL LODs (read entire data.bin, no points lost).
        int  = extract that single LOD level only.

    Binary layout of data.bin (32 bytes per splat):
      Offset  0–11:  XYZ position as 3 × float32
      Offset 12–14:  SH DC coefficients as 3 × uint8 (base color)
      Offset    15:  Opacity as uint8 (quantized, needs sigmoid decode)
      Offset 16–25:  Packed splat attributes (proprietary scale/rotation)
      Offset 26–31:  Zero padding

    Returns
    -------
    tuple of (o3d.geometry.PointCloud, np.ndarray or None, np.ndarray or None)
        If extract_opacity=True, second element is the opacity array.
        Otherwise, second element is None.
        Third element is the flatness array (min_scale/max_scale per splat)
        when the scale attribute could be decoded, else None.
    """
    import struct
    import json

    scan_dir = os.path.dirname(os.path.abspath(file_path))
    data_bin = os.path.join(scan_dir, "data.bin")
    index_bin = os.path.join(scan_dir, "index.bin")
    attrs_file = os.path.join(scan_dir, "attrs.lcp")

    # ── Validate scan folder ──
    if not os.path.isfile(data_bin):
        raise FileNotFoundError(
            f"data.bin not found in scan folder: {scan_dir}\n"
            f"Expected sibling file next to: {file_path}"
        )

    data_size = os.path.getsize(data_bin)
    total_splats = data_size // BYTES_PER_SPLAT

    if data_size % BYTES_PER_SPLAT != 0:
        print(f"  WARNING: data.bin size ({data_size}) is not a clean multiple "
              f"of {BYTES_PER_SPLAT}. Trailing {data_size % BYTES_PER_SPLAT} bytes ignored.")

    print(f"  Scan folder: {scan_dir}")
    print(f"  data.bin:    {data_size / (1024**2):.1f} MB  ({total_splats:,} total splats)")

    # ── Read scene metadata if available ──
    if os.path.isfile(attrs_file):
        try:
            with open(attrs_file, 'r') as f:
                attrs = json.load(f)
            scene_name = attrs.get("name", "unknown")
            version = attrs.get("version", "unknown")
            print(f"  Scene:       {scene_name}")
            print(f"  LCC version: {version}")
        except Exception:
            pass

    # ── Parse LOD boundaries from index.bin ──
    lod_offsets = _parse_lcc_index(index_bin, data_size)

    if lod is not None and lod_offsets is not None:
        # Single LOD mode — extract one specific level
        n_lods = len(lod_offsets)
        print(f"  LOD levels:  {n_lods}")
        for i, (start, end) in enumerate(lod_offsets):
            n_pts = (end - start) // BYTES_PER_SPLAT
            size_mb = (end - start) / (1024**2)
            marker = " ◄" if i == lod else ""
            print(f"    LOD {i}: {n_pts:>10,} splats  ({size_mb:6.1f} MB){marker}")

        if lod >= n_lods:
            print(f"  WARNING: Requested LOD {lod} exceeds available ({n_lods}). "
                  f"Falling back to LOD {n_lods - 1}.")
            lod = n_lods - 1

        read_start, read_end = lod_offsets[lod]
        n_splats = (read_end - read_start) // BYTES_PER_SPLAT
        print(f"  Loading LOD {lod}: {n_splats:,} splats "
              f"(bytes {read_start:,}–{read_end:,})")
    else:
        # All LODs combined — read entire data.bin (no points lost)
        read_start, read_end = 0, total_splats * BYTES_PER_SPLAT
        if lod_offsets is not None:
            n_lods = len(lod_offsets)
            print(f"  LOD levels:  {n_lods}")
            for i, (start, end) in enumerate(lod_offsets):
                n_pts = (end - start) // BYTES_PER_SPLAT
                size_mb = (end - start) / (1024**2)
                print(f"    LOD {i}: {n_pts:>10,} splats  ({size_mb:6.1f} MB)")
            print(f"  Mode:        ALL LODs combined")
        else:
            print(f"  index.bin not found or unreadable. Loading all splats.")
        print(f"  Loading ALL: {total_splats:,} splats "
              f"(bytes {read_start:,}–{read_end:,})")

    # ── Read data from data.bin ──
    # Per-splat binary layout (LCC White Paper §3c, 32 bytes):
    #   0-11:  Position XYZ    (3 × float32)
    #   12-15: Color RGBA      (4 × uint8)
    #   16-21: Scale XYZ       (3 × uint16, compressed — needs meta min/max)
    #   22-25: Rotation xyzw   (1 × uint32, packed smallest-three quaternion)
    #   26-31: Normal XYZ      (3 × uint16, currently always zero)
    dt = np.dtype([
        ('xyz',      '<f4', (3,)),  # 12 bytes: Position
        ('rgba',     'u1',  (4,)),  #  4 bytes: Color RGBA
        ('scale',    '<u2', (3,)),  #  6 bytes: Scale (compressed uint16)
        ('rotation', '<u4'),        #  4 bytes: Rotation (packed quaternion)
        ('normal',   '<u2', (3,)),  #  6 bytes: Normal (zero in current scans)
    ])                              # Total: 32 bytes

    with open(data_bin, 'rb') as f:
        f.seek(read_start)
        raw = f.read(read_end - read_start)

    records = np.frombuffer(raw, dtype=dt)

    # ── Extract positions ──
    positions = records['xyz'].astype(np.float64)

    # ── Filter non-finite points ──
    finite_mask = np.isfinite(positions).all(axis=1)
    if not finite_mask.all():
        n_bad = (~finite_mask).sum()
        print(f"  WARNING: {n_bad:,} non-finite points removed.")
        records = records[finite_mask]
        positions = positions[finite_mask]

    # ── Decode colors (SH decode on RGB bytes — produces correct results) ──
    colors = _decode_sh_color(records['rgba'][:, :3])
    print(f"  SH colors decoded: RGB mean=({colors[:,0].mean():.3f}, "
          f"{colors[:,1].mean():.3f}, {colors[:,2].mean():.3f})")

    # ── Build Open3D point cloud ──
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # ── Extract opacity if requested ──
    opacities = None
    if extract_opacity:
        raw_opacity = records['rgba'][:, 3].astype(np.float64) / 255.0
        opacities = raw_opacity
        print(f"  Opacity extracted: range=[{opacities.min():.3f}, {opacities.max():.3f}], "
              f"mean={opacities.mean():.3f}")

    # ── Derive normals from scale + rotation (covariance approach) ──
    # Read meta.lcc (the .lcc file itself) for scale min/max interpolation.
    # Flatness filtering was previously applied here with a hardcoded
    # threshold; it now lives in GaussianPreprocessingStrategy as an
    # adaptive loop so we return both splat normals AND flatness unfiltered.
    derived_normals = False
    flatness = None
    try:
        with open(file_path, 'r') as f:
            meta = json.load(f)

        # Find scale attribute min/max for interpolation
        scale_attr = None
        for attr in meta.get("attributes", []):
            if attr.get("name") == "scale":
                scale_attr = attr
                break

        if scale_attr is not None:
            scale_min = np.array(scale_attr["min"], dtype=np.float64)
            scale_max = np.array(scale_attr["max"], dtype=np.float64)

            # Decode scale: uint16 → real scale via linear interpolation
            raw_scale = records['scale'].astype(np.float64)
            scales = scale_min + (raw_scale / 65535.0) * (scale_max - scale_min)

            # Decode rotation: packed uint32 → quaternion [x,y,z,w]
            quats = _decode_compressed_quaternions(records['rotation'])

            # Derive normals: thinnest axis of oriented ellipsoid = surface normal
            normals = _derive_normals_from_splat_geometry(scales, quats)
            pcd.normals = o3d.utility.Vector3dVector(normals)
            derived_normals = True

            # Diagnostic: report scale statistics
            print(f"  Scale decoded: mean=({scales[:,0].mean():.4f}, "
                  f"{scales[:,1].mean():.4f}, {scales[:,2].mean():.4f})")
            print(f"  Rotation decoded: {len(quats):,} quaternions")

            # Flatness: ratio of smallest to largest Gaussian scale axis.
            # 0 = perfect pancake / surface-aligned; 1 = sphere / noise.
            flatness = scales.min(axis=1) / (scales.max(axis=1) + 1e-12)
            print(f"  Splat flatness: mean={flatness.mean():.3f}, "
                  f"median={np.median(flatness):.3f} "
                  f"(0=pancake/surface, 1=sphere/noise)")
            print(f"  COVARIANCE NORMALS DERIVED for {len(normals):,} splats")
            print(f"  Flatness array returned unfiltered — downstream "
                  f"strategy controls the cut.")
        else:
            print(f"  WARNING: No 'scale' attribute in meta — "
                  f"falling back to PCA normals")

    except Exception as e:
        print(f"  WARNING: Could not derive covariance normals: {e}")
        print(f"  Falling back to PCA normal estimation downstream")

    print(f"  Loaded {len(pcd.points):,} points with colors" +
          (" + opacity" if extract_opacity else "") +
          (" + covariance normals" if derived_normals else "") +
          (" + flatness" if flatness is not None else ""))

    return pcd, opacities, flatness


def _parse_lcc_index(index_path: str, data_size: int) -> list:
    """
    Parse LOD byte boundaries from an LCC index.bin file.

    index.bin layout (reverse-engineered from XGRIDS Lixel format v1.0.1):
      Bytes 0–15:  Header — 4 × uint32
      Bytes 16+:   LOD descriptor entries — 16 bytes each (4 × uint32):
        [0]: chunk count for this LOD
        [1]: sub-chunk count
        [2]: cumulative byte offset (= end of this LOD in data.bin)
        [3]: padding (0)

    Returns list of (start, end) tuples, or None if parsing fails.
    """
    import struct

    if not os.path.isfile(index_path):
        return None

    try:
        with open(index_path, 'rb') as f:
            idx = f.read()

        if len(idx) < 32:
            return None

        lod_end_offsets = []
        prev_offset = 0
        entry_idx = 0

        while True:
            pos = 16 + entry_idx * 16
            if pos + 16 > len(idx):
                break

            chunk_count, sub_count, end_offset, pad = struct.unpack_from('<IIII', idx, pos)

            if end_offset <= prev_offset or end_offset > data_size:
                break

            lod_end_offsets.append(end_offset)
            prev_offset = end_offset
            entry_idx += 1

        if not lod_end_offsets:
            return None

        lod_ranges = []
        starts = [0] + lod_end_offsets
        ends = lod_end_offsets + [data_size]

        for start, end in zip(starts, ends):
            if 0 <= start < end <= data_size:
                lod_ranges.append((start, end))

        return lod_ranges if lod_ranges else None

    except Exception as e:
        print(f"  WARNING: Failed to parse index.bin: {e}")
        return None


# ════════════════════════════════════════════════════════════════
#  UNIFIED LOADER (single entry point)
# ════════════════════════════════════════════════════════════════

_FORMAT_LOADERS = {
    '.ply': load_ply,
    '.las': load_las,
    '.laz': load_las,
    '.lcc': load_lcc,
}


def load_point_cloud(file_path: str, lod: int = None) -> o3d.geometry.PointCloud:
    """
    Load a point cloud from any supported format into an Open3D PointCloud.

    Parameters
    ----------
    file_path : str
        Path to the point cloud file (.ply, .las, .laz, or .lcc).
    lod : int or None, optional
        Level of detail for .lcc files.
        None (default) = combine ALL LODs (no points lost).
        0 = full resolution LOD only.
        Ignored for other formats.

    Returns
    -------
    open3d.geometry.PointCloud
        The loaded point cloud with points (and colors/normals if available).
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Point cloud file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    supported = ', '.join(sorted(_FORMAT_LOADERS.keys()))

    if ext not in _FORMAT_LOADERS:
        raise ValueError(
            f"Unsupported point cloud format: '{ext}'\n"
            f"Supported formats: {supported}"
        )

    print(f"LOADING: {os.path.basename(file_path)}  (format: {ext})")

    if ext == '.lcc':
        pcd = _FORMAT_LOADERS[ext](file_path, lod=lod)
    else:
        pcd = _FORMAT_LOADERS[ext](file_path)

    print(f"LOADED:  {len(pcd.points):,} points")

    return pcd