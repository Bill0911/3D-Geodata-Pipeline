import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def segment_objects_hybrid(pcd, eps=0.1, min_points=50, angle_threshold=15.0):
    print(f"Running Recursive Hybrid Segmentation (Epsilon: {eps}, Angle: {angle_threshold}°)...")
    
    # 1. Initial Spatial Clustering (DBSCAN) - finds 'Wall + Furniture' blocks
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points))
    max_label = labels.max()
    
    final_labels = labels.copy()
    current_new_label = max_label + 1
    
    for i in range(max_label + 1):
        cluster_indices = np.where(labels == i)[0]
        if len(cluster_indices) < min_points: continue
            
        cluster_pcd = pcd.select_by_index(cluster_indices)
        normals = np.asarray(cluster_pcd.normals)
        
        # Calculate deviation from the cluster's dominant orientation (the Wall)
        avg_normal = np.mean(normals, axis=0)
        dot_products = np.abs(np.dot(normals, avg_normal))
        angles = np.degrees(np.arccos(np.clip(dot_products, -1.0, 1.0)))
        
        # Identify points that 'break' the wall's smoothness (the Furniture)
        furniture_indices_in_cluster = np.where(angles > angle_threshold)[0]
        
        if len(furniture_indices_in_cluster) > min_points:
            furniture_pcd = cluster_pcd.select_by_index(furniture_indices_in_cluster)
            
            # RE-CLUSTER the furniture points to separate distinct objects
            sub_labels = np.array(furniture_pcd.cluster_dbscan(eps=eps, min_points=min_points//2))
            
            for sub_i in range(sub_labels.max() + 1):
                real_indices = cluster_indices[furniture_indices_in_cluster[np.where(sub_labels == sub_i)[0]]]
                final_labels[real_indices] = current_new_label
                current_new_label += 1

    print(f"Hybrid refinement created {current_new_label} distinct segments.")
    colors = plt.get_cmap("tab20")(final_labels / (final_labels.max() if final_labels.max() > 0 else 1))
    colors[final_labels < 0] = 0 
    pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
    
    return pcd, final_labels