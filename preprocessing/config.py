from dataclasses import dataclass
from typing import Optional


@dataclass
class PreprocessingConfig:
    """All tunable parameters for the preprocessing pipeline."""

    # ── Voxel downsampling ──
    voxel_size: float = 0.03
    coarse_voxel_size: Optional[float] = None
    # If set, a coarse pass runs first to tame extreme density peaks
    # before the fine pass at voxel_size. Used by Gaussian strategy.

    # Adaptive voxel sizing — when True, voxel_size is overridden at runtime
    # to voxel_spacing_multiplier × median nearest-neighbor distance of the
    # raw cloud. Removes per-scan voxel_size tuning.
    adaptive_voxel: bool = True
    voxel_spacing_multiplier: float = 2.5

    # ── Outlier removal ──
    nb_neighbors: int = 16
    std_multiplier: float = 2  # legacy Open3D SOR (used by Gaussian only)

    # MAD-based outlier removal — robust replacement for std_multiplier.
    # A point is dropped when its mean k-NN distance d satisfies
    # (d - median(d)) / MAD(d) > mad_multiplier. MAD is insensitive to
    # heavy-tailed outliers, so this generalizes across scan types without
    # the std_multiplier<1.7 ceiling-stripping cliff.
    mad_multiplier: float = 3.0

    # ── Normal estimation ──
    normal_radius_multiplier: int = 4
    # Multiplied by voxel_size to get the search radius for normals.
    # LiDAR: 4 (points sit ON surfaces, small radius suffices)
    # Gaussian: 6 (points float NEAR surfaces, wider radius averages out thickness)

    normal_max_nn: int = 16
    # Max neighbors for normal estimation.
    # LiDAR: 16
    # Gaussian: 30 (more neighbors smooth over thick-band noise)

    consistency_threshold: float = 0.2  # legacy normal-agreement filter

    # PCA planarity filter — drops points whose local surface variation
    # σ = λ_min / (λ1+λ2+λ3) sits in the top quantile (least planar). Data-
    # driven cutoff, no per-scan tuning. 0.10 = drop bottom 10% planarity.
    planarity_quantile: float = 0.10

    # ── Memory / parallelism ──
    # Workers for scipy cKDTree.query — each worker holds its own query
    # buffers, so on RAM-constrained machines lower this. -1 = all cores.
    kdtree_workers: int = -1

    # Hard cap on post-voxel point count. If the adaptive voxel size leaves
    # more than this, the voxel is enlarged by (n/target)^(1/3) and the
    # cloud is re-downsampled. Open3D's orient_normals_consistent_tangent_plane
    # is the practical RAM bottleneck downstream — it can use 2–4× cloud size,
    # so 4M is a safe ceiling on a 16 GB box.
    max_voxel_points: int = 4_000_000

    # Streaming chunked load for .las/.laz — voxel-downsamples each chunk
    # on the fly so the raw cloud never fully materializes in memory.
    # Peak RAM stays at ~chunk_size × 24 bytes (XYZ float64) regardless of
    # input size. No effect on .ply / .lcc.
    streaming_las_load: bool = True
    las_chunk_size: int = 2_000_000

    # ── Density pre-check ──
    density_check_enabled: bool = True
    # Enable the density warning before preprocessing starts.

    max_point_count: int = 30_000_000
    # Total point count above which the warning triggers.

    max_spatial_density: Optional[float] = None
    # Spatial density (pts/m²) threshold. None = disabled.
    # Research suggests diminishing returns above ~500 pts/m².
    # Only available for LAS/LAZ (from header) and LCC (quick XYZ read).

    # ── Gaussian-specific ──
    min_opacity: float = 0.3
    # Discard splats with opacity below this value.
    # Only used by GaussianPreprocessingStrategy.

    # ── Adaptive flatness filter (Gaussian only) ──
    # Starting at flatness_max_initial, the loop tightens the threshold by
    # flatness_step until aligned_frac ≥ target_aligned_frac, point count
    # falls below min_point_floor, or flatness_max_min is reached.
    target_aligned_frac: float = 0.65
    min_point_floor: int = 250_000
    flatness_max_initial: float = 0.30
    flatness_max_min: float = 0.05
    flatness_step: float = 0.05

    # ── Manhattan-world snap (gated) ──
    # Snaps normals within tolerance_deg of pure vertical/horizontal to the
    # corresponding axis. Valid for axis-aligned indoor scans; destructive
    # for curved walls.
    manhattan_snap: bool = False
    manhattan_tolerance_deg: float = 12.0

    # ── Bilateral normal smoothing (gated) ──
    # Averages each normal with neighbor normals that agree within
    # bilateral_angle_deg. Pulls mis-oriented splats toward neighborhood
    # consensus — targets the "bathtub" in the Gaussian alignment histogram.
    bilateral_smoothing: bool = False
    bilateral_iterations: int = 2
    bilateral_angle_deg: float = 20.0

    @classmethod
    def lidar_defaults(cls) -> "PreprocessingConfig":
        """Default parameters tuned for LiDAR point clouds (.ply, .las, .laz)."""
        return cls(
            voxel_size=0.05,
            coarse_voxel_size=None,
            nb_neighbors=16,
            std_multiplier=2.5,
            normal_radius_multiplier=4,
            normal_max_nn=16,
            consistency_threshold=0.55,
            density_check_enabled=True,
            max_point_count=30_000_000,
            max_spatial_density=None,
            min_opacity=0.3,
        )

    @classmethod
    def gaussian_defaults(cls) -> "PreprocessingConfig":
        """Default parameters tuned for Gaussian Splatting clouds (.lcc)."""
        return cls(
            voxel_size=0.057,
            coarse_voxel_size=0.025,
            nb_neighbors=16,
            std_multiplier=3.3,
            normal_radius_multiplier=6,
            normal_max_nn=30,
            consistency_threshold=0.76,
            density_check_enabled=True,
            max_point_count=2_000_000,
            max_spatial_density=None,
            min_opacity=0.3,
            target_aligned_frac=0.65,
            min_point_floor=250_000,
            flatness_max_initial=0.30,
            flatness_max_min=0.05,
            flatness_step=0.05,
            manhattan_snap=True,
            manhattan_tolerance_deg=12.0,
            bilateral_smoothing=True,
            bilateral_iterations=2,
            bilateral_angle_deg=20.0,
        )