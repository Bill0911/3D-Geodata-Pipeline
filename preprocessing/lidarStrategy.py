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

from .base import PreprocessingStrategy, _ui
from .config import PreprocessingConfig
from .file_loader import load_point_cloud


class LiDARPreprocessingStrategy(PreprocessingStrategy):
    """Preprocessing strategy for LiDAR point clouds."""

    def __init__(self, config: PreprocessingConfig = None):
        super().__init__(config or PreprocessingConfig.lidar_defaults())

    def preprocess(self, file_path: str, output_path: str | None = None) -> str:
        """Run the LiDAR preprocessing pipeline. Returns the .ply path."""
        cfg = self.config

        pcd = load_point_cloud(file_path)
        n_raw = len(pcd.points)
        _ui(f"Loaded LiDAR cloud: {n_raw:,} raw points")

        pcd = self._center_cloud(pcd)

        pcd = pcd.voxel_down_sample(voxel_size=cfg.voxel_size)
        _ui(f"Voxel downsample (size={cfg.voxel_size}): "
            f"{n_raw:,} → {len(pcd.points):,}")

        pcd = self._statistical_outlier_removal(pcd)
        # Skip orientation on the dirty cloud — the consistency filter is
        # sign-invariant (uses |n·n'|), so the first orient pass is wasted
        # work and risks locking in a bad sign-propagation on noisy points.
        pcd = self._estimate_normals(pcd, orient=False)
        pcd = self._normal_consistency_filter(pcd)
        pcd = self._estimate_normals(pcd)

        pcd_path = self._save_outputs(file_path, pcd, output_path=output_path)
        _ui(f"Final: {len(pcd.points):,} points "
            f"(kept {100 * len(pcd.points) / max(n_raw, 1):.1f}% of raw)")
        return pcd_path