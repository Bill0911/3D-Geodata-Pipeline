import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def segment_objects_hybrid(pcd, eps=0.1, min_points=50, angle_threshold=15.0):
    """
    Implements the Hybrid Approach from the research. 
    Groups points that are spatially close AND have smooth normal transitions.
    """
    print(f"Running Hybrid Segmentation (Epsilon: {eps}, Angle: {angle_threshold}°)...")
    
    # 1. Initial Spatial Clustering (DBSCAN)
    # This finds groups that are physically close.
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points))
    max_label = labels.max()
    
    # 2. Normal-Aware Refinement
    # For each cluster found, we check if it should be split because 
    # the normals change too sharply (e.g. wall to cabinet top).
    final_labels = labels.copy()
    current_new_label = max_label + 1
    
    # We iterate through the main clusters to refine them
    for i in range(max_label + 1):
        cluster_indices = np.where(labels == i)[0]
        if len(cluster_indices) < min_points:
            continue
            
        cluster_pcd = pcd.select_by_index(cluster_indices)
        normals = np.asarray(cluster_pcd.normals)
        
        # If the cluster has massive variations in normals, 
        # it likely contains both a wall and furniture.
        # We can detect 'sharp corners' by comparing point normals to the cluster average.
        avg_normal = np.mean(normals, axis=0)
        dot_products = np.abs(np.dot(normals, avg_normal))
        angles = np.degrees(np.arccos(np.clip(dot_products, -1.0, 1.0)))
        
        # Points that deviate significantly from the main orientation 
        # are likely the 'attached' furniture.
        deviating_points = np.where(angles > angle_threshold)[0]
        
        if len(deviating_points) > min_points:
            # We assign a new unique color/label to the deviating part (the furniture)
            final_labels[cluster_indices[deviating_points]] = current_new_label
            current_new_label += 1

    print(f"Hybrid refinement created {current_new_label} distinct segments.")
    
    # 3. Apply Colors
    colors = plt.get_cmap("tab20")(final_labels / (final_labels.max() if final_labels.max() > 0 else 1))
    colors[final_labels < 0] = 0 # Noise is black
    pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
    
    return pcd, final_labels