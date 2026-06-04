"""Verify whether the backend's manual render offset equals our discarded
preprocessing center (`pcd_center`).

Run from the REPO ROOT on Windows (where open3d/numpy are installed):

    python verify_offset.py

Paste the three printed lines back into the chat.
"""
import numpy as np

from preprocessing.file_loader import load_gaussian_cloud
from preprocessing.config import PreprocessingConfig

# Raw office scan (the .lcc the backend also converted to Potree)
PATH = r"C:\Users\dober\Desktop\office\office_bill_clearer_version.lcc"

cfg = PreprocessingConfig.gaussian_defaults()   # min_opacity = 0.3

pcd, opac, _ = load_gaussian_cloud(PATH)
pcd = pcd.select_by_index(np.where(opac >= cfg.min_opacity)[0])
c = pcd.get_center()

backend = np.array([4.845, -1.475, 0.682])
print("pcd_center =", np.round(c, 3))
print("backend    =", backend)
print("delta      =", np.round(c - backend, 3))
