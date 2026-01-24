import open3d as o3d
from utils.file_loader import load_config, load_file
from utils.preprocessing import estimate_normals
from utils.ransac import detect_multiple_planes

def run_pipeline(config):
    pcd = load_file(config["IO"]["default_input_path"])
    pcd = pcd.voxel_down_sample(voxel_size=config["PROCESSING"]["voxel_size"])
    pcd = estimate_normals(pcd, config)
    
    planes, furniture = detect_multiple_planes(pcd, config)
    
    if config["VISUALIZATION"]["show_result"]:
        o3d.visualization.draw_geometries(planes + [furniture], window_name="Clean Pipeline Result")

if __name__ == "__main__":
    config = load_config()
    if config:
        run_pipeline(config)