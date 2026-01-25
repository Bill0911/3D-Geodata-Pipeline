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
    max_planes = params.get("max_planes", 10)
    threshold = compute_adaptive_threshold(pcd)
    
    current_pcd = pcd
    final_planes = []
    horizontal_count = 0

    for i in range(max_planes):
        if len(current_pcd.points) < 1000: break 
        
        model, inliers = current_pcd.segment_plane(threshold, 3, params["iterations"])
        label = analyze_and_label_planes(model)
        
        # 1. Protect Floor/Ceiling
        if label == "Horizontal":
            horizontal_count += 1
            if horizontal_count > 2: continue 

        # 2. THE FIX: Connectivity Check for Walls
        if label == "Vertical":
            plane_pcd = current_pcd.select_by_index(inliers)
            
            # Run a quick DBSCAN on the 'wall' points to check connectivity
            # We use a tight epsilon to see if the surface is continuous
            cluster_labels = np.array(plane_pcd.cluster_dbscan(eps=threshold*2, min_points=20))
            
            # If the 'wall' is split into many small pieces (e.g., separate cabinets),
            # it is likely furniture. We skip extraction to let Phase 4 handle it.
            if len(np.unique(cluster_labels)) > 2: 
                print(f"Rejected fragmented Vertical plane {i+1} - protecting for Phase 4.")
                continue
            
            # Also check if the largest piece is actually 'wall-sized'
            # (e.g., must be at least 10% of the room's remaining points)
            if len(inliers) < (len(pcd.points) * 0.10):
                print(f"Rejected small Vertical plane {i+1} (possible furniture).")
                continue

        plane_pcd = current_pcd.select_by_index(inliers)
        plane_pcd.paint_uniform_color([0.8, 0.2, 0.6] if label == "Horizontal" else [0, 1, 0])
        
        final_planes.append(plane_pcd)
        current_pcd = current_pcd.select_by_index(inliers, invert=True)

    return final_planes, current_pcd