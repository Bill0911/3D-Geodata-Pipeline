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
    5. PCA planarity filter (drop bottom quantile of (λ2-λ1)/λ3)
    6. Estimate normals on the clean cloud (radius × 4, max_nn = 16)
    7. Save outputs
"""

import gc
import os

from .base import PreprocessingStrategy, _ui, compute_median_nn_spacing
from .config import PreprocessingConfig
from .file_loader import load_point_cloud, load_las_streaming


class LiDARPreprocessingStrategy(PreprocessingStrategy):
    """Preprocessing strategy for LiDAR point clouds."""

    def __init__(self, config: PreprocessingConfig = None):
        super().__init__(config or PreprocessingConfig.lidar_defaults())

    def preprocess(self, file_path: str) -> str:
        """Run the LiDAR preprocessing pipeline. Returns the .ply path."""
        cfg = self.config
        ext = os.path.splitext(file_path)[1].lower()

        # Streaming chunked load + voxel downsample for .las/.laz so the raw
        # cloud never fully materializes. For .ply we have to fall back to
        # the in-memory loader (Open3D has no streaming reader).
        if cfg.streaming_las_load and ext in (".las", ".laz"):
            voxel = self._estimate_streaming_voxel(file_path)
            pcd = load_las_streaming(file_path, voxel_size=voxel,
                                     chunk_size=cfg.las_chunk_size)
            cfg.voxel_size = voxel
            n_raw = len(pcd.points)
            _ui(f"Streaming load complete: {n_raw:,} points "
                f"@ voxel={voxel*1000:.1f}mm")
            pcd = self._center_cloud(pcd)
        else:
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

        # Hard cap on point count — the orient-normals step downstream uses
        # 2-4× cloud size in RAM, so honoring this budget is essential.
        pcd = self._enforce_point_budget(pcd)
        gc.collect()

        pcd = self._mad_outlier_removal(pcd)
        # Planarity filter uses point-based PCA — no normals needed.
        # Skipping a pre-filter normal estimation avoids allocating a
        # discarded N×3 normals array plus the orient-tangent-plane graph.
        pcd = self._planarity_filter(pcd)
        pcd = self._estimate_normals(pcd)

        gc.collect()
        pcd_path = self._save_outputs(file_path, pcd)
        _ui(f"Final: {len(pcd.points):,} points "
            f"(kept {100 * len(pcd.points) / max(n_raw, 1):.1f}% of raw)")
        return pcd_path

    def _estimate_streaming_voxel(self, file_path: str) -> float:
        """Pick a voxel size for streaming load by sniffing the first chunk.

        Reads only the first ~200k points of the LAS, computes the median
        nearest-neighbor spacing on that sample, multiplies by the
        configured spacing multiplier. Cheap (~50MB peak) and accurate
        enough to match the in-memory adaptive-voxel path.
        """
        cfg = self.config
        try:
            import laspy
        except ImportError:
            return cfg.voxel_size

        import numpy as np
        with laspy.open(file_path) as reader:
            sample_size = min(200_000, reader.header.point_count)
            it = reader.chunk_iterator(sample_size)
            chunk = next(it)
            sample = np.column_stack(
                [chunk.x, chunk.y, chunk.z]
            ).astype(np.float64)

        spacing = compute_median_nn_spacing(sample, workers=cfg.kdtree_workers)
        if spacing <= 0:
            return cfg.voxel_size
        voxel = spacing * cfg.voxel_spacing_multiplier
        _ui(f"Streaming voxel estimate: spacing={spacing*1000:.1f}mm · "
            f"voxel={voxel*1000:.1f}mm (× {cfg.voxel_spacing_multiplier})")
        return voxel

    def _enforce_point_budget(self, pcd):
        """Re-downsample with a larger voxel if cloud exceeds max_voxel_points.

        For uniform surface coverage post-voxel point count scales as
        voxel_size^-2, so scaling the voxel by (n/target)^(1/2) yields the
        target. Apply with a small safety margin (× 1.05).
        """
        cfg = self.config
        n = len(pcd.points)
        if n <= cfg.max_voxel_points:
            return pcd

        scale = (n / cfg.max_voxel_points) ** 0.5 * 1.05
        new_voxel = cfg.voxel_size * scale
        _ui(f"Point-budget cap: {n:,} > {cfg.max_voxel_points:,} · "
            f"voxel {cfg.voxel_size*1000:.1f}mm → {new_voxel*1000:.1f}mm")
        cfg.voxel_size = new_voxel
        pcd = pcd.voxel_down_sample(voxel_size=new_voxel)
        _ui(f"After cap: {len(pcd.points):,} points")
        return pcd