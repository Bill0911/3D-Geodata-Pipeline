import open3d as o3d
import numpy as np
from sklearn.neighbors import KDTree

def compute_adaptive_threshold(pcd):
    points = np.asarray(pcd.points)
    tree = KDTree(points, leaf_size=2)
    nearest_dist, _ = tree.query(points, k=8)
    nearest_dist_mean = np.mean(nearest_dist[:, 1:], axis=0)
    threshold = np.max(nearest_dist_mean) + np.std(nearest_dist_mean)
    return threshold

def analyze_and_label_planes(plane_model):
    a, b, c, d = plane_model
    normal = np.array([a, b, c])
    up_vector = np.array([0, 0, 1])
    dot_product = np.dot(normal, up_vector)
    angle = np.degrees(np.arccos(np.clip(abs(dot_product), -1.0, 1.0)))
    if angle < 10: return "Horizontal"
    elif 80 < angle < 100: return "Vertical"
    return "Slanted"

def detect_multiple_planes(pcd, config):
    params = config["PROCESSING"]["RANSAC"]
    max_planes = params.get("max_planes", 5)
    threshold = compute_adaptive_threshold(pcd) if params["use_adaptive_threshold"] else params["manual_threshold"]
    
    current_pcd = pcd
    detected_planes = []
    colors = [[1, 0, 0.6], [0, 1, 0], [1, 0.5, 0], [0, 1, 1], [1, 1, 0]]

    for i in range(max_planes):
        if len(current_pcd.points) < 100: break
        plane_model, inliers = current_pcd.segment_plane(
            distance_threshold=threshold, 
            ransac_n=3, 
            num_iterations=params["iterations"]
        )
        
        label = analyze_and_label_planes(plane_model)
        plane_pcd = current_pcd.select_by_index(inliers)
        plane_pcd.paint_uniform_color(colors[i % len(colors)])
        
        detected_planes.append(plane_pcd)
        current_pcd = current_pcd.select_by_index(inliers, invert=True)
        print(f"Plane {i+1} ({label}) Detected.")

    return detected_planes, current_pcd