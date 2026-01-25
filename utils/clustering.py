import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def cluster_furniture(pcd, eps=0.02, min_points=20):
    print(f"Clustering furniture (Epsilon: {eps}, Min Points: {min_points})...")
    
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=True))

    max_label = labels.max()
    print(f"Point cloud has {max_label + 1} clusters detected.")
 
    colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
    colors[labels < 0] = 0
    pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])

    return pcd, labels