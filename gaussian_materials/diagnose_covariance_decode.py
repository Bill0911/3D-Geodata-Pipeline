"""
Diagnostic script — verify scale+rotation decode from LCC Gaussian scans.

Runs 4 automated checks on the loaded cloud + generates a normal-direction
colored .ply for visual verification.

Usage:
    python gaussian_materials/diagnose_covariance_decode.py <path_to_.lcc>
"""

import os
import sys
import json
import numpy as np
import open3d as o3d

# Force UTF-8 output on Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from preprocessing.file_loader import (
    load_gaussian_cloud,
    _decode_compressed_quaternions,
    _derive_normals_from_splat_geometry,
)


def diagnose(lcc_path: str):
    print("=" * 65)
    print(f"COVARIANCE DECODE DIAGNOSTIC")
    print("=" * 65)
    print(f"File: {lcc_path}\n")

    # ── Load ──
    pcd, opacities, flatness = load_gaussian_cloud(lcc_path)

    # Re-load raw records for direct scale/quat inspection
    with open(lcc_path, 'r') as f:
        meta = json.load(f)
    scale_attr = next(a for a in meta['attributes'] if a['name'] == 'scale')
    scale_min = np.array(scale_attr['min'])
    scale_max = np.array(scale_attr['max'])

    scan_dir = os.path.dirname(os.path.abspath(lcc_path))
    data_bin = os.path.join(scan_dir, 'data.bin')

    dt = np.dtype([
        ('xyz', '<f4', (3,)), ('rgba', 'u1', (4,)),
        ('scale', '<u2', (3,)), ('rotation', '<u4'),
        ('normal', '<u2', (3,)),
    ])
    raw = np.fromfile(data_bin, dtype=dt)
    raw_scale = raw['scale'].astype(np.float64)
    scales = scale_min + (raw_scale / 65535.0) * (scale_max - scale_min)
    quats = _decode_compressed_quaternions(raw['rotation'])
    normals = np.asarray(pcd.normals)

    print("\n" + "-" * 65)
    print("CHECK 1 — Quaternion unit-norm")
    print("-" * 65)
    qnorms = np.linalg.norm(quats, axis=1)
    print(f"  |q| mean={qnorms.mean():.6f}  std={qnorms.std():.6f}")
    print(f"  |q| min={qnorms.min():.6f}  max={qnorms.max():.6f}")
    print(f"  NaN count: {np.isnan(quats).sum()}")
    ok1 = abs(qnorms.mean() - 1.0) < 0.01 and qnorms.std() < 0.01
    print(f"  {'PASS' if ok1 else 'FAIL'} — expect |q| ≈ 1.0 ± 0.01")

    print("\n" + "-" * 65)
    print("CHECK 2 — Scale range matches meta.lcc")
    print("-" * 65)
    print(f"  meta.scale.min = {scale_min}")
    print(f"  meta.scale.max = {scale_max}")
    print(f"  decoded min    = {scales.min(axis=0)}")
    print(f"  decoded max    = {scales.max(axis=0)}")
    ok2 = (np.allclose(scales.min(axis=0), scale_min, atol=1e-3) and
           np.allclose(scales.max(axis=0), scale_max, atol=1e-3))
    print(f"  {'PASS' if ok2 else 'FAIL'} — decoded range should match meta")

    print("\n" + "-" * 65)
    print("CHECK 3 — Splat flatness distribution")
    print("-" * 65)
    flatness = scales.min(axis=1) / (scales.max(axis=1) + 1e-12)
    print(f"  flatness mean   = {flatness.mean():.3f}")
    print(f"  flatness median = {np.median(flatness):.3f}")
    print(f"  flatness <0.3   = {(flatness < 0.3).sum() / len(flatness) * 100:.1f}%")
    print(f"  flatness <0.1   = {(flatness < 0.1).sum() / len(flatness) * 100:.1f}%")
    ok3 = np.median(flatness) < 0.35
    print(f"  {'PASS' if ok3 else 'FAIL'} — median < 0.35 = pancake-shaped splats")

    print("\n" + "-" * 65)
    print("CHECK 4 — Normal direction histogram (12 azimuth bins)")
    print("-" * 65)
    abs_n = np.abs(normals)
    dominant = np.argmax(abs_n, axis=1)
    for ax, name in enumerate(['X', 'Y', 'Z']):
        pct = (dominant == ax).sum() / len(normals) * 100
        print(f"  Dominant {name}: {pct:.1f}%")

    vertical_axis = np.argmin([
        np.asarray(pcd.points)[:, 0].max() - np.asarray(pcd.points)[:, 0].min(),
        np.asarray(pcd.points)[:, 1].max() - np.asarray(pcd.points)[:, 1].min(),
        np.asarray(pcd.points)[:, 2].max() - np.asarray(pcd.points)[:, 2].min(),
    ])
    print(f"  Likely vertical axis: {['X','Y','Z'][vertical_axis]}")

    # Azimuth histogram on horizontal normals
    horiz = normals.copy()
    horiz[:, vertical_axis] = 0
    hlen = np.linalg.norm(horiz, axis=1)
    valid = hlen > 0.3
    ax0, ax1 = [i for i in range(3) if i != vertical_axis]
    az = np.arctan2(horiz[valid, ax1], horiz[valid, ax0]) % np.pi
    hist, edges = np.histogram(az, bins=12, range=(0, np.pi))
    max_bin = hist.max()
    print(f"  Azimuth bins (wall orientations):")
    for i, h in enumerate(hist):
        bar = '#' * int(40 * h / max_bin)
        print(f"    {np.degrees(edges[i]):5.0f}°: {bar} {h:,}")
    # 2-3 strong peaks = Manhattan-world (good); flat = noise
    top3 = np.sort(hist)[-3:].sum() / hist.sum()
    ok4 = top3 > 0.40
    print(f"  Top-3 bin share: {top3*100:.1f}%")
    print(f"  {'PASS' if ok4 else 'FAIL'} — top 3 bins > 40% = clustered wall directions")

    print("\n" + "=" * 65)
    checks = [ok1, ok2, ok3, ok4]
    passed = sum(checks)
    print(f"SUMMARY: {passed}/4 checks passed")
    print("=" * 65)

    # ── Visual ground-truth: colored .ply ──
    out_path = os.path.join(_ROOT, 'gaussian_materials',
                            'normals_colored.ply')
    print(f"\nGenerating normal-direction colored .ply for visual check...")
    # Map normal XYZ → RGB (absolute value so ±n → same color)
    colors = np.abs(normals)
    vis = o3d.geometry.PointCloud()
    vis.points = pcd.points
    vis.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(out_path, vis)
    print(f"  Saved: {out_path}")
    print(f"  Open in MeshLab/CloudCompare. Expected:")
    print(f"    Floor/ceiling → one pure color (up/down axis)")
    print(f"    Each wall    → its own pure color")
    print(f"    If decode is wrong → random/noisy colors")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python diagnose_covariance_decode.py <path_to_.lcc>")
        sys.exit(1)
    diagnose(sys.argv[1])
