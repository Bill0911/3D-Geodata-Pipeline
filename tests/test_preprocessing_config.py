"""
Tests for preprocessing/config.py — PreprocessingConfig dataclass.

Verifies factory methods produce correct defaults and that LiDAR vs
Gaussian configurations differ where expected.
"""

from preprocessing.config import PreprocessingConfig


class TestPreprocessingConfig:

    def test_default_construction(self):
        config = PreprocessingConfig()
        assert config.voxel_size == 0.03
        assert config.nb_neighbors == 16

    def test_lidar_defaults(self):
        config = PreprocessingConfig.lidar_defaults()
        assert config.voxel_size == 0.05
        assert config.coarse_voxel_size is None
        assert config.std_multiplier == 1.8
        assert config.normal_radius_multiplier == 4
        assert config.normal_max_nn == 16
        assert config.consistency_threshold == 0.70

    def test_gaussian_defaults(self):
        config = PreprocessingConfig.gaussian_defaults()
        assert config.voxel_size == 0.03
        assert config.coarse_voxel_size == 0.025
        assert config.std_multiplier == 3.0
        assert config.normal_radius_multiplier == 6
        assert config.normal_max_nn == 30
        assert config.consistency_threshold == 0.60

    def test_gaussian_has_wider_normal_search(self):
        lidar = PreprocessingConfig.lidar_defaults()
        gauss = PreprocessingConfig.gaussian_defaults()
        assert gauss.normal_radius_multiplier > lidar.normal_radius_multiplier
        assert gauss.normal_max_nn > lidar.normal_max_nn

    def test_gaussian_is_more_tolerant(self):
        lidar = PreprocessingConfig.lidar_defaults()
        gauss = PreprocessingConfig.gaussian_defaults()
        assert gauss.consistency_threshold < lidar.consistency_threshold
        assert gauss.std_multiplier > lidar.std_multiplier

    def test_custom_override(self):
        config = PreprocessingConfig(voxel_size=0.1, nb_neighbors=32)
        assert config.voxel_size == 0.1
        assert config.nb_neighbors == 32
        # Other fields should keep defaults
        assert config.std_multiplier == 2

