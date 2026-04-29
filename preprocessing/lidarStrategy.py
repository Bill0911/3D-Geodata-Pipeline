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
    3. Adaptive voxel downsample (voxel = k × median NN spacing)
    4. MAD-based outlier removal (median + m × MAD on mean k-NN distance)
    5. Estimate normals (radius × 4, max_nn = 16)
    6. PCA planarity filter (drop bottom quantile of (λ2-λ1)/λ3)
    7. Re-estimate normals on clean cloud
    8. Save outputs
"""

from .base import PreprocessingStrategy, _ui
from .config import PreprocessingConfig
from .file_loader import load_point_cloud


class LiDARPreprocessingStrategy(PreprocessingStrategy):
    """Preprocessing strategy for LiDAR point clouds."""

    def __init__(self, config: PreprocessingConfig = None):
        super().__init__(config or PreprocessingConfig.lidar_defaults())

    def preprocess(self, file_path: str) -> str:
        """Run the LiDAR preprocessing pipeline. Returns the .ply path."""
        cfg = self.config

        pcd = load_point_cloud(file_path)
        n_raw = len(pcd.points)
        _ui(f"Loaded LiDAR cloud: {n_raw:,} raw points")

        pcd = self._center_cloud(pcd)

        if cfg.adaptive_voxel:
            pcd = self._adaptive_voxel_downsample(pcd)
        else:
            pcd = pcd.voxel_down_sample(voxel_size=cfg.voxel_size)
            _ui(f"Voxel downsample (size={cfg.voxel_size}): "
                f"{n_raw:,} → {len(pcd.points):,}")

        pcd = self._mad_outlier_removal(pcd)
        pcd = self._estimate_normals(pcd)
        pcd = self._planarity_filter(pcd)
        pcd = self._estimate_normals(pcd)

        pcd_path = self._save_outputs(file_path, pcd)
        _ui(f"Final: {len(pcd.points):,} points "
            f"(kept {100 * len(pcd.points) / max(n_raw, 1):.1f}% of raw)")
        return pcd_path