"""
RANSAC output quality evaluator.

Reads the saved RANSAC outputs (plane_models.npy + point cloud files) and
grades the segmentation quality. Shows a visual health chart on WARN/FAIL.

Called automatically from run_pipeline.py after RANSAC completes, before
clustering is launched.

Grade logic
-----------
FAIL  — any condition that will almost certainly produce wrong downstream results:
        no walls, no floor, or height_range too small (floor/ceiling misdetected)
WARN  — conditions worth flagging, but pipeline can still run:
        few wall planes, no ceiling, high REST ratio, low wall capture rate
PASS  — all checks clear; pipeline continues without prompting
"""

import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ── Grading thresholds ────────────────────────────────────────────────────────

_FAIL_CONDITIONS = {
    'no_walls':         lambda m: m['n_wall'] == 0,
    'no_floor':         lambda m: m['n_floor'] == 0,
    'height_too_low':   lambda m: m['height_range'] < 1.5,
}

_WARN_CONDITIONS = {
    'few_wall_planes':  lambda m: 0 < m['n_wall_planes'] < 3,
    'no_wall_planes':   lambda m: m['n_wall_planes'] == 0 and m['n_wall'] > 0,
    'no_ceiling':       lambda m: m['n_ceiling'] == 0,
    'high_rest':        lambda m: m['rest_ratio'] > 0.70,
    'height_too_high':  lambda m: m['height_range'] > 6.0,
}

_LABELS = {
    'no_walls':        'No walls detected',
    'no_floor':        'No floor detected',
    'height_too_low':  'height_range < 1.5 m — floor/ceiling likely misdetected',
    'few_wall_planes': 'Fewer than 3 wall planes (open-plan layout or walls missed?)',
    'no_wall_planes':  'No wall equations saved — cluster classification degraded',
    'no_ceiling':      'No ceiling detected',
    'high_rest':       'REST > 70% of input — RANSAC segmented very little',
    'height_too_high': 'height_range > 6 m — warehouse or multi-storey overlap?',
}


# ── Public API ────────────────────────────────────────────────────────────────

def evaluate_ransac(run_folder: str, base_name: str, interactive: bool = True) -> dict:
    """
    Load saved RANSAC outputs and grade segmentation quality.

    Parameters
    ----------
    run_folder : str
        Path to the RANSAC run folder (contains *_floor.ply, *_walls.ply,
        *_ceiling.ply, *_rest.ply, *_plane_models.npy).
    base_name : str
        File prefix used by RANSAC (e.g. "map_lidar").

    Returns
    -------
    dict
        grade   : "PASS" | "WARN" | "FAIL" | "SKIP"
        metrics : computed values used for grading
        issues  : list of (key, severity) tuples for flagged conditions
    """
    print("\n── RANSAC Health Check ───────────────────────────────────────────")

    # Layout-aware: read RANSAC artifacts from <run>/stages/ransac/ when
    # the run folder uses the new layout, otherwise fall back to flat.
    import sys
    _here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    from pipeline_paths import stage_dir
    ransac_dir = stage_dir(run_folder, "ransac", create=False)

    plane_data_path = os.path.join(ransac_dir, f"{base_name}_plane_models.npy")
    if not os.path.exists(plane_data_path):
        # Legacy fallback
        plane_data_path = os.path.join(run_folder, f"{base_name}_plane_models.npy")
    if not os.path.exists(plane_data_path):
        print(f"  [SKIP] plane_models.npy not found — cannot evaluate.")
        return {"grade": "SKIP", "metrics": {}, "issues": []}

    plane_data = np.load(plane_data_path, allow_pickle=True).item()

    def _count_pts(suffix):
        for d in (ransac_dir, run_folder):
            path = os.path.join(d, f"{base_name}_{suffix}.ply")
            if os.path.exists(path):
                pcd = o3d.io.read_point_cloud(path)
                return len(pcd.points)
        return 0

    n_floor   = _count_pts("floor")
    n_ceiling = _count_pts("ceiling")
    n_wall    = _count_pts("walls")
    n_rest    = _count_pts("rest")
    n_total   = n_floor + n_ceiling + n_wall + n_rest

    height_range  = float(plane_data.get('height_range', 0.0))
    n_wall_planes = len(plane_data.get('wall_planes', []))
    rest_ratio    = n_rest / max(n_total, 1)

    metrics = {
        'n_floor':       n_floor,
        'n_ceiling':     n_ceiling,
        'n_wall':        n_wall,
        'n_rest':        n_rest,
        'n_total':       n_total,
        'height_range':  height_range,
        'n_wall_planes': n_wall_planes,
        'rest_ratio':    rest_ratio,
    }

    # ── Grade ─────────────────────────────────────────────────────────────────
    fail_hits = [k for k, fn in _FAIL_CONDITIONS.items() if fn(metrics)]
    warn_hits = [k for k, fn in _WARN_CONDITIONS.items() if fn(metrics)]

    if fail_hits:
        grade = "FAIL"
        grade_color = "red"
    elif warn_hits:
        grade = "WARN"
        grade_color = "orange"
    else:
        grade = "PASS"
        grade_color = "green"

    # ── Console summary ───────────────────────────────────────────────────────
    def _pct(n):
        return f"{100 * n / max(n_total, 1):.1f}%"

    print(f"  Floor:         {n_floor:>10,} pts  ({_pct(n_floor)})")
    print(f"  Ceiling:       {n_ceiling:>10,} pts  ({_pct(n_ceiling)})")
    print(f"  Walls:         {n_wall:>10,} pts  ({_pct(n_wall)})  [{n_wall_planes} plane(s)]")
    print(f"  REST:          {n_rest:>10,} pts  ({_pct(n_rest)})")
    print(f"  height_range:  {height_range:.2f} m")

    issues = [(k, "FAIL") for k in fail_hits] + [(k, "WARN") for k in warn_hits]
    if issues:
        print(f"\n  Issues:")
        for key, severity in issues:
            print(f"    [{severity}] {_LABELS[key]}")

    color_map = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}
    reset = "\033[0m"
    print(f"\n  Result: {color_map.get(grade, '')}{grade}{reset}")

    if grade == "PASS":
        return {"grade": grade, "metrics": metrics, "issues": []}

    # ── Visualization (WARN / FAIL only, interactive mode only) ───────────────
    if interactive:
        _show_health_chart(metrics, grade, grade_color, issues, base_name)

    return {"grade": grade, "metrics": metrics, "issues": issues}


# ── Chart ─────────────────────────────────────────────────────────────────────

def _show_health_chart(metrics, grade, grade_color, issues, base_name):
    """Render a two-panel RANSAC health chart and block until the user closes it."""
    n_floor   = metrics['n_floor']
    n_ceiling = metrics['n_ceiling']
    n_wall    = metrics['n_wall']
    n_rest    = metrics['n_rest']
    n_total   = metrics['n_total']

    fig, (ax_bar, ax_info) = plt.subplots(
        1, 2, figsize=(13, 5),
        gridspec_kw={'width_ratios': [3, 2]}
    )
    fig.patch.set_facecolor("#1e1e1e")

    # ── Left panel: stacked horizontal bar ────────────────────────────────────
    ax_bar.set_facecolor("#2b2b2b")

    bar_data = [
        ("Floor",   n_floor,   "#56c26e"),
        ("Ceiling", n_ceiling, "#f0e566"),
        ("Walls",   n_wall,    "#4a9eff"),
        ("REST",    n_rest,    "#cc4444"),
    ]

    left = 0
    for lbl, val, col in bar_data:
        pct = 100 * val / max(n_total, 1)
        ax_bar.barh(0, val, left=left, color=col, height=0.5,
                    label=f"{lbl}  {pct:.1f}%")
        if pct > 4:
            ax_bar.text(left + val / 2, 0, f"{pct:.1f}%",
                        ha='center', va='center',
                        color='#1e1e1e', fontsize=9, fontweight='bold')
        left += val

    ax_bar.set_xlim(0, max(n_total, 1) * 1.03)
    ax_bar.set_yticks([])
    ax_bar.set_xlabel("Point count", color="white", fontsize=11)
    ax_bar.tick_params(colors="white")
    for spine in ax_bar.spines.values():
        spine.set_edgecolor("#555555")
    ax_bar.legend(loc='lower right', facecolor="#2b2b2b",
                  edgecolor="#555555", labelcolor="white", fontsize=9)
    ax_bar.set_title("Point Distribution", color="white", fontsize=12, pad=8)

    # ── Right panel: health indicator table ───────────────────────────────────
    ax_info.set_facecolor("#2b2b2b")
    ax_info.set_axis_off()

    grade_hex = {"red": "#e05252", "orange": "#f0a500", "green": "#56c26e"}
    grade_col = grade_hex[grade_color]

    indicators = [
        ("floor pts",     f"{n_floor:,}",          n_floor > 0),
        ("ceiling pts",   f"{n_ceiling:,}",         n_ceiling > 0),
        ("wall pts",      f"{n_wall:,}",             n_wall > 0),
        ("wall planes",   str(metrics['n_wall_planes']),
                          metrics['n_wall_planes'] >= 2),
        ("height_range",  f"{metrics['height_range']:.2f} m",
                          1.8 <= metrics['height_range'] <= 6.0),
        ("REST ratio",    f"{metrics['rest_ratio']*100:.1f}%",
                          metrics['rest_ratio'] <= 0.70),
    ]

    y = 0.93
    ax_info.text(0.05, y, "Health Indicators",
                 color="white", fontsize=11, fontweight='bold',
                 transform=ax_info.transAxes)
    y -= 0.13

    for label, value, ok in indicators:
        sym_col = "#56c26e" if ok else "#e05252"
        sym = "✓" if ok else "✗"
        ax_info.text(0.05, y, f"  {sym}  {label}:",
                     color=sym_col, fontsize=10, transform=ax_info.transAxes)
        ax_info.text(0.70, y, value,
                     color="white", fontsize=10, transform=ax_info.transAxes)
        y -= 0.10

    if issues:
        y -= 0.04
        ax_info.text(0.05, y, "Issues:",
                     color="#f0a500", fontsize=10, fontweight='bold',
                     transform=ax_info.transAxes)
        y -= 0.10
        for key, severity in issues:
            sev_col = "#e05252" if severity == "FAIL" else "#f0a500"
            text = _LABELS[key]
            if len(text) > 40:
                text = text[:37] + "..."
            ax_info.text(0.05, y, f"  [{severity}] {text}",
                         color=sev_col, fontsize=8, transform=ax_info.transAxes)
            y -= 0.09

    fig.suptitle(
        f"RANSAC Health — {grade}  |  {base_name}  |  {n_total:,} pts total",
        color=grade_col, fontsize=13, y=0.98,
    )

    plt.tight_layout()
    plt.show()
    plt.close(fig)
