"""
Public API for the preprocessing stage.

Usage:
    from preprocessing import run_preprocessing
    preprocessed_path = run_preprocessing("scene.lcc")
    preprocessed_path = run_preprocessing("scan.ply")

    # Or with custom config:
    from preprocessing import run_preprocessing
    from preprocessing.config import PreprocessingConfig

    config = PreprocessingConfig.gaussian_defaults()
    config.min_opacity = 0.5
    preprocessed_path = run_preprocessing("scene.lcc", config=config)
"""

import os

from .base import PreprocessingStrategy
from .config import PreprocessingConfig
from .density_check import check_cloud_density
from .lidarStrategy import LiDARPreprocessingStrategy
from .gaussianStrategy import GaussianPreprocessingStrategy

_GAUSSIAN_FORMATS = {'.lcc'}
_LIDAR_FORMATS = {'.ply', '.las', '.laz'}


def create_strategy(
    file_path: str,
    config: PreprocessingConfig = None,
) -> PreprocessingStrategy:
    """
    Auto-detect format from file extension and return the correct strategy.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext in _GAUSSIAN_FORMATS:
        strategy = GaussianPreprocessingStrategy(
            config or PreprocessingConfig.gaussian_defaults()
        )
        print(f"FORMAT DETECTED: Gaussian Splatting ({ext})")
    elif ext in _LIDAR_FORMATS:
        strategy = LiDARPreprocessingStrategy(
            config or PreprocessingConfig.lidar_defaults()
        )
        print(f"FORMAT DETECTED: LiDAR ({ext})")
    else:
        supported = sorted(_LIDAR_FORMATS | _GAUSSIAN_FORMATS)
        raise ValueError(
            f"Unsupported format: '{ext}'\n"
            f"Supported formats: {', '.join(supported)}"
        )

    return strategy


def run_preprocessing(
    file_path: str,
    config: PreprocessingConfig = None,
) -> str:
    """
    Single entry point for the preprocessing stage.

    Auto-detects the input format, selects the appropriate strategy
    (LiDAR or Gaussian), runs the full pipeline, and returns the
    path to the preprocessed .ply file.

    Parameters
    ----------
    file_path : str
        Path to the raw input file (.ply, .las, .laz, or .lcc).
    config : PreprocessingConfig

    Returns
    -------
    str
        Path to the preprocessed .ply file, ready for RANSAC.

    Example
    -------
    >>> from preprocessing import run_preprocessing
    >>> path = run_preprocessing("hall_way.lcc")
    FORMAT DETECTED: Gaussian Splatting (.lcc)
    ...
    GAUSSIAN PREPROCESSING COMPLETED
    >>> path
    'C:/Users/.../hall_way_preprocessed.ply'
    """
    strategy = create_strategy(file_path, config)

    if not check_cloud_density(file_path, strategy.config):
        return None

    return strategy.preprocess(file_path)
