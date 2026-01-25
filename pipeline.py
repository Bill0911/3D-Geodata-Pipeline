import open3d as o3d
from utils.file_loader import load_config, load_file
from utils.preprocessing import estimate_normals
from utils.ransac import detect_multiple_planes
from utils.clustering import cluster_furniture
from utils.segmentation import segment_objects_hybrid

def run_pipeline(config):
    # ... (Phase 1 & 2 loading/preprocessing) ...
    pcd = load_file(config["IO"]["default_input_path"])
    pcd = pcd.voxel_down_sample(voxel_size=config["PROCESSING"]["voxel_size"])
    pcd = estimate_normals(pcd, config)
    
    # Phase 3: RANSAC (Only for Floor and Ceiling)
    # We only remove the horizontal shell to leave walls for Hybrid Segmentation
    planes, remaining_points = detect_multiple_planes(pcd, config)

    # Phase 4: Hybrid Segmentation (Normal-Aware)
    # This will separate the vertical walls from the cabinets attached to them
    clustered_scene, labels = segment_objects_hybrid(
        remaining_points,
        eps=0.10,            # Spatial search radius
        min_points=50,       # Density requirement
        angle_threshold=20.0 # Sharpness threshold to break clusters
    )
    
    if config["VISUALIZATION"]["show_result"]:
        o3d.visualization.draw_geometries(planes + [clustered_scene])

if __name__ == "__main__":
    config = load_config()
    if config:
        run_pipeline(config)