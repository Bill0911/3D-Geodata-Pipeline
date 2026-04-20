"""
Preprocessing quality evaluator — Normal Quality check.

Loads a preprocessed .ply file and displays an interactive histogram of
normal alignment quality. The histogram shows the distribution of
|normal · vertical_axis| across all points.

Interpretation:
  - Good cloud:  bimodal — peaks near 0.0 (walls) and near 1.0 (floor/ceiling)
  - Bad normals: flat or unimodal distribution — normals are random/inconsistent

Called automatically from run.py after preprocessing completes.
"""

import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from .base import (
    detect_vertical_axis,
    compute_aligned_fraction,
    VERTICAL_THRESHOLD,
    HORIZONTAL_THRESHOLD,
)


# ── Scan-type detection ───────────────────────────────────────────────────────
_GAUSSIAN_FORMATS = {'.lcc'}
_LIDAR_FORMATS    = {'.ply', '.las', '.laz'}

# Pass/Warn/Fail aligned-fraction thresholds differ by scan type because
# Gaussian covariance normals always have more middle spread than LiDAR PCA normals.
_THRESHOLDS = {
    "lidar":    {"pass": 0.75, "warn": 0.60},   # FAIL < 0.60
    "gaussian": {"pass": 0.65, "warn": 0.55},   # matches adaptive target
}


def evaluate_normals(pcd_path: str, source_path: str = None) -> dict:
    """
    Load a preprocessed .ply, compute normal alignment, display histogram.

    Parameters
    ----------
    pcd_path : str
        Path to the *_preprocessed.ply file produced by preprocessing.
    source_path : str, optional
        Path to the original raw input file (.lcc / .ply / .las / .laz).
        Used to detect scan type so the correct pass/warn/fail thresholds
        are applied. If omitted, falls back to LiDAR thresholds.
    """
    print("\n── Normal Quality Evaluation ─────────────────────────────────────")

    # ── Detect scan type from original file extension ─────────────────────────
    if source_path is not None:
        ext = os.path.splitext(source_path)[1].lower()
        if ext in _GAUSSIAN_FORMATS:
            scan_type = "gaussian"
        else:
            scan_type = "lidar"
    else:
        scan_type = "lidar"   # safe fallback

    thresholds = _THRESHOLDS[scan_type]
    print(f"  Scan type: {scan_type.upper()}  "
          f"(PASS ≥ {thresholds['pass']*100:.0f}%  "
          f"WARN ≥ {thresholds['warn']*100:.0f}%  "
          f"FAIL < {thresholds['warn']*100:.0f}%)")

    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    if len(normals) == 0 or not pcd.has_normals():
        print("  [SKIP] No normals found in file — cannot evaluate.")
        return {"grade": "SKIP", "aligned_frac": 0.0, "scan_type": scan_type}

    # ── Detect vertical axis ──────────────────────────────────────────────────
    v_axis = detect_vertical_axis(points)
    axis_name = ["X", "Y", "Z"][v_axis]
    print(f"  Vertical axis detected: {axis_name} (axis {v_axis})")

    # ── Compute alignment scores (shared with preprocessing.base) ─────────────
    metrics = compute_aligned_fraction(normals, v_axis)
    aligned_frac = metrics["aligned_frac"]
    n_horizontal = metrics["n_horizontal"]
    n_vertical = metrics["n_vertical"]
    n_total = metrics["n_total"]
    alignment = np.abs(normals[:, v_axis])

    # ── Pass / Warn / Fail ────────────────────────────────────────────────────
    if aligned_frac >= thresholds["pass"]:
        grade = "PASS"
        verdict_color = "green"
        verdict = "PASS — normals look well-structured"
    elif aligned_frac >= thresholds["warn"]:
        grade = "WARN"
        verdict_color = "orange"
        verdict = (
            f"WARN — marginal normal quality  "
            f"({aligned_frac*100:.1f}% aligned)\n"
            f"  → Consider increasing consistency_threshold"
        )
    else:
        grade = "FAIL"
        verdict_color = "red"
        verdict = (
            f"FAIL — poor normal quality  "
            f"({aligned_frac*100:.1f}% aligned, need ≥{thresholds['warn']*100:.0f}%)\n"
            f"  → Try increasing consistency_threshold or reducing std_multiplier"
        )

    print(f"  Total points:       {n_total:,}")
    print(f"  Horizontal (≥{HORIZONTAL_THRESHOLD}): {n_horizontal:,}  "
          f"({100*n_horizontal/n_total:.1f}%)")
    print(f"  Vertical   (≤{VERTICAL_THRESHOLD}): {n_vertical:,}  "
          f"({100*n_vertical/n_total:.1f}%)")
    print(f"  Aligned total:      {aligned_frac*100:.1f}%")
    print(f"  RESULT: {grade} — {verdict}")

    # ── Plot only fires on WARN / FAIL ────────────────────────────────────────
    # A PASS grade means the cloud is good enough to trust blindly — skip the
    # histogram so the pipeline can continue to RANSAC without user interaction.
    if grade == "PASS":
        return {
            "grade": grade,
            "aligned_frac": aligned_frac,
            "scan_type": scan_type,
        }

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#1e1e1e")
    ax.set_facecolor("#2b2b2b")

    n_bins = 50
    counts, bin_edges, patches = ax.hist(
        alignment, bins=n_bins, range=(0.0, 1.0),
        color="#4a9eff", edgecolor="#1e1e1e", linewidth=0.4,
    )

    # Shade wall region (left) and floor/ceiling region (right)
    for patch, left in zip(patches, bin_edges[:-1]):
        right = left + (bin_edges[1] - bin_edges[0])
        mid = (left + right) / 2
        if mid <= VERTICAL_THRESHOLD:
            patch.set_facecolor("#56c26e")   # green = good wall normals
        elif mid >= HORIZONTAL_THRESHOLD:
            patch.set_facecolor("#f0a500")   # amber = good floor/ceiling normals
        else:
            patch.set_facecolor("#4a9eff")   # blue = mixed / transitional

    # Threshold lines
    ax.axvline(VERTICAL_THRESHOLD,   color="#56c26e", linestyle="--",
               linewidth=1.2, label=f"Wall threshold ({VERTICAL_THRESHOLD})")
    ax.axvline(HORIZONTAL_THRESHOLD, color="#f0a500", linestyle="--",
               linewidth=1.2, label=f"Floor/ceiling threshold ({HORIZONTAL_THRESHOLD})")

    # Labels
    ax.set_xlabel("|normal · vertical axis|", color="white", fontsize=12)
    ax.set_ylabel("Point count", color="white", fontsize=12)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")

    # Legend
    wall_patch    = mpatches.Patch(color="#56c26e",
                                   label=f"Wall normals ≤{VERTICAL_THRESHOLD}  "
                                         f"({100*n_vertical/n_total:.1f}%)")
    hfloor_patch  = mpatches.Patch(color="#f0a500",
                                   label=f"H/V normals ≥{HORIZONTAL_THRESHOLD}  "
                                         f"({100*n_horizontal/n_total:.1f}%)")
    mixed_patch   = mpatches.Patch(color="#4a9eff",
                                   label="Mixed / transitional")
    ax.legend(handles=[wall_patch, hfloor_patch, mixed_patch],
              facecolor="#2b2b2b", edgecolor="#555555", labelcolor="white",
              fontsize=9)

    # Title with verdict
    title_color_map = {"green": "#56c26e", "orange": "#f0a500", "red": "#e05252"}
    title_color = title_color_map[verdict_color]
    ax.set_title(
        f"Normal Quality — {grade}  |  Aligned: {aligned_frac*100:.1f}%  "
        f"[{scan_type.upper()}]",
        color=title_color, fontsize=13, pad=10,
    )

    fig.suptitle(
        f"File: {pcd_path.split('/')[-1].split(chr(92))[-1]}  |  "
        f"{n_total:,} points  |  Vertical axis: {axis_name}",
        color="#aaaaaa", fontsize=9, y=0.98,
    )

    plt.tight_layout()
    plt.show()

    return {
        "grade": grade,
        "aligned_frac": aligned_frac,
        "scan_type": scan_type,
    }
