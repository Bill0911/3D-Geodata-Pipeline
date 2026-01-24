import open3d as o3d

def estimate_normals(pcd, config):
    params = config["PROCESSING"]["NORMAL_ESTIMATION"]
    if not params["enable"]: return pcd
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=params["radius"], max_nn=params["max_nn"]
        )
    )
    return pcd