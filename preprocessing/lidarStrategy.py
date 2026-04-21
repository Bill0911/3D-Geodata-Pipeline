"""
preprocessing/lidar_strategy.py
===============================
Preprocessing strategy for LiDAR point clouds (.ply, .las, .laz).

Points from LiDAR scanners sit directly ON surfaces with roughly uniform
density. Normal estimation works reliably with a small search radius
because neighbors are genuinely co-planar.

Pipeline:
    1. Load via file_loader.load_point_cloud()
    2. Center at origin
    3. Single-pass voxel downsample
    4. Statistical outlier removal
    5. Estimate normals (radius × 4, max_nn = 16)
    6. Normal consistency filter (threshold = 0.95)
    7. Re-estimate normals on clean cloud
    8. Save outputs
"""

from .base import PreprocessingStrategy
from .config import PreprocessingConfig
from .file_loader import load_point_cloud


class LiDARPreprocessingStrategy(PreprocessingStrategy):
    """Preprocessing strategy for LiDAR point clouds."""

    def __init__(self, config: PreprocessingConfig = None):
        super().__init__(config or PreprocessingConfig.lidar_defaults())

    def preprocess(self, file_path: str) -> str:
        """
        Run the LiDAR preprocessing pipeline.

        Returns path to the preprocessed .ply file.
        """
        cfg = self.config

        print("=" * 60)
        print("LIDAR PREPROCESSING PIPELINE")
        print("=" * 60)

        # ── Step 1: Load ──
        print("\n[1/8] LOADING POINT CLOUD...")
        pcd = load_point_cloud(file_path)
        n_raw = len(pcd.points)
        print(f"INITIAL POINT CLOUD HAS {n_raw:,} POINTS.")

        # ── Step 2: Center ──
        print("\n[2/8] CENTERING...")
        pcd = self._center_cloud(pcd)

        # ── Step 3: Voxel downsample (single pass) ──
        print(f"\n[3/8] VOXEL DOWNSAMPLING (voxel_size={cfg.voxel_size})...")
        pcd = pcd.voxel_down_sample(voxel_size=cfg.voxel_size)
        print(f"  DOWNSAMPLING COMPLETED: {len(pcd.points):,} POINTS REMAINING")

        # ── Step 4: Outlier removal ──
        print(f"\n[4/8] STATISTICAL OUTLIER REMOVAL...")
        pcd = self._statistical_outlier_removal(pcd)

        # ── Step 5: Normal estimation ──
        print(f"\n[5/7] NORMAL ESTIMATION...")
        pcd = self._estimate_normals(pcd)

        # ── Step 6: Normal consistency filter ──
        print(f"\n[6/7] SURFACE NOISE FILTERING (PARALLELIZED)...")
        pcd = self._normal_consistency_filter(pcd)

        # ── Step 7: Re-estimate normals on clean cloud ──
        print(f"\n[7/7] RE-ESTIMATING NORMALS ON CLEAN POINT CLOUD...")
        pcd = self._estimate_normals(pcd)

        # ── Save ──
        print("\nSAVING OUTPUTS...")
        pcd_path = self._save_outputs(file_path, pcd)

        # ── Summary ──
        print("\n" + "=" * 60)
        print("LIDAR PREPROCESSING COMPLETED")
        print("=" * 60)
        print(f"  Raw points:             {n_raw:,}")
        print(f"  Final points:           {len(pcd.points):,}")
        print(f"  Output: {pcd_path}")

        return pcd_path