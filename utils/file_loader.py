import open3d as o3d
import numpy as np
import laspy
import os
import json

def load_config(config_path="config.json"):
    if not os.path.exists(config_path): return None
    with open(config_path, 'r') as f:
        return json.load(f)

def load_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext in ['.las', '.laz']:
        las = laspy.read(file_path)
        points = np.vstack((las.x, las.y, las.z)).transpose()
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if hasattr(las, 'red'):
            scale = 65535.0 if np.max(las.red) > 255 else 255.0
            pcd.colors = o3d.utility.Vector3dVector(np.vstack((las.red, las.green, las.blue)).transpose() / scale)
        return pcd
    return o3d.io.read_point_cloud(file_path)