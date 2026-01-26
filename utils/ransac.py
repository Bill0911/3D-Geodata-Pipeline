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

def get_dominant_axis(pcd):
    """
    Finds the largest plane (Floor) and determines the Up-Vector and Height-Index automatically.
    """
    # Quick RANSAC to find the biggest plane (Floor)
    plane_model, inliers = pcd.segment_plane(distance_threshold=0.1, ransac_n=3, num_iterations=1000)
    [a, b, c, d] = plane_model
    normal = np.array([a, b, c])
    
    # Check which axis the normal is closest to
    abs_normal = np.abs(normal)
    axis_idx = np.argmax(abs_normal) # 0=X, 1=Y, 2=Z
    
    up_vector = np.zeros(3)
    up_vector[axis_idx] = 1.0 # e.g., [0, 0, 1]
    
    print(f"AUTO-DETECT: Dominant Floor Normal is {normal}")
    print(f"AUTO-DETECT: Setting UP-Axis to index {axis_idx} (0=X, 1=Y, 2=Z)")
    
    return up_vector, axis_idx

def analyze_and_label_planes(plane_model, up_vector):
    normal = np.array(plane_model[:3])
    
    # Calculate angle between Plane Normal and Up Vector
    dot_product = np.dot(normal, up_vector)
    angle = np.degrees(np.arccos(np.clip(abs(dot_product), -1.0, 1.0)))
    
    if angle < 15: return "Horizontal"       # Parallel to Floor
    elif 75 < angle < 105: return "Vertical" # Perpendicular to Floor
    return "Slanted"

def detect_multiple_planes(pcd, config):
    params = config["PROCESSING"]["RANSAC"]
    max_planes = params.get("max_planes", 15)
    
    # 1. AUTO-DETECT AXIS
    up_vector, height_axis_idx = get_dominant_axis(pcd)
    
    if params.get("use_adaptive_threshold", False):
        threshold = compute_adaptive_threshold(pcd)
    else:
        threshold = params.get("manual_threshold", 0.05)
    
    print(f"Using Threshold: {threshold}")

    current_pcd = pcd
    final_planes = []       
    furniture_planes = []   
    
    # FIX: Counter for Horizontal Planes (Floor/Ceiling)
    horizontal_count = 0

    for i in range(max_planes):
        if len(current_pcd.points) < 1000: break 
        
        # 2. Detect Plane
        model, inliers = current_pcd.segment_plane(threshold, 3, params["iterations"])
        label = analyze_and_label_planes(model, up_vector) 
        plane_pcd = current_pcd.select_by_index(inliers)
        
        # 3. Check Height
        points_array = np.asarray(plane_pcd.points)
        min_h = points_array[:, height_axis_idx].min()
        max_h = points_array[:, height_axis_idx].max()
        height = max_h - min_h
        
        # 4. Logic: Is it Furniture?
        total_scene_points = len(pcd.points)
        is_furniture = False

        # --- LOGIC A: Vertical Furniture (Cabinets/Fridges) ---
        if label == "Vertical":
            if height < 2.2: # Short vertical plane
                print(f"Plane {i} (Vert): Height {height:.2f}m -> Furniture.")
                is_furniture = True
            elif len(inliers) < (total_scene_points * 0.05): # Narrow vertical plane
                print(f"Plane {i} (Vert): Small points -> Furniture.")
                is_furniture = True

        # --- LOGIC B: Horizontal Furniture (Tables/Countertops) ---
        # FIX: If we already found 2 big horizontal planes (Floor + Ceiling),
        # any NEW horizontal plane is likely a Table top.
        if label == "Horizontal":
            if horizontal_count >= 2:
                print(f"Plane {i} (Horiz): Extra Horizontal Plane -> Table/Furniture.")
                is_furniture = True
            else:
                horizontal_count += 1 # Count this as Floor or Ceiling

        # 5. Action
        if is_furniture:
            furniture_planes.append(plane_pcd) # Save for DBSCAN
        else:
            # It is Structural (Wall/Floor). Paint and Remove.
            if label == "Horizontal":
                plane_pcd.paint_uniform_color([0.8, 0.2, 0.6]) # Pink (Floor/Ceiling)
            else:
                plane_pcd.paint_uniform_color([0, 1, 0])       # Green (Walls)
            final_planes.append(plane_pcd)

        # 6. Remove points to find the next plane
        current_pcd = current_pcd.select_by_index(inliers, invert=True)

    # 7. Add furniture back for DBSCAN
    for furn_plane in furniture_planes:
        current_pcd += furn_plane

    return final_planes, current_pcd