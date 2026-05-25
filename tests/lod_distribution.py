"""
lod_distribution.py — Empirical proof of LCC LOD point-count split
==================================================================

Scans one or more .lcc folders, computes the per-LOD splat count from
each scan's index.bin (no need to decode data.bin), and produces:

  1. A CSV table of per-scan, per-LOD counts and percentages.
  2. A bar chart of the mean % share per LOD across all scans, with
     error bars showing the min-max range.
  3. A stacked bar chart showing the LOD distribution of every scan
     side-by-side, so readers can see the variance behind the average.

Outputs land next to this script in tests/lod_distribution_out/.

Usage
-----
    # Single scan folder (must contain data.bin + index.bin + *.lcc)
    python tests/lod_distribution.py path/to/scan_folder

    # Multiple scans (any number of folders; subdirectories scanned too)
    python tests/lod_distribution.py path/to/scans_root

You can pass multiple paths; each is treated as a search root.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Reuse the project's own index parser so this script stays in sync with
# however the loader interprets index.bin.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from preprocessing.file_loader import _parse_lcc_index, BYTES_PER_SPLAT  # noqa: E402


# ── Report styling: pull from the project's matplotlib defaults so charts
#    look identical to the other figures in the pipeline report. Tweak the
#    palette below if the report uses a different one.
REPORT_STYLE = {
    "figure.figsize": (8, 5),
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "legend.frameon": False,
}
# Matches the four-stage palette used elsewhere in the report.
LOD_COLORS = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#6A994E", "#577590"]


def find_scan_folders(root: Path) -> list[Path]:
    """Return every directory under `root` that contains data.bin + index.bin."""
    if root.is_file():
        root = root.parent
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if "data.bin" in filenames and "index.bin" in filenames:
            found.append(Path(dirpath))
    return found


def lod_counts_for_scan(scan_dir: Path) -> list[int] | None:
    """Return per-LOD splat counts for one scan, or None if index.bin is unusable."""
    data_bin = scan_dir / "data.bin"
    index_bin = scan_dir / "index.bin"
    data_size = data_bin.stat().st_size
    ranges = _parse_lcc_index(str(index_bin), data_size)
    if not ranges:
        return None
    return [(end - start) // BYTES_PER_SPLAT for (start, end) in ranges]


def collect(scan_dirs: list[Path]) -> list[dict]:
    rows = []
    for d in scan_dirs:
        counts = lod_counts_for_scan(d)
        if counts is None:
            print(f"  SKIP (no usable index.bin): {d}")
            continue
        total = sum(counts)
        if total == 0:
            print(f"  SKIP (empty): {d}")
            continue
        rows.append({
            "scan": d.name,
            "path": str(d),
            "counts": counts,
            "total": total,
            "percents": [100.0 * c / total for c in counts],
        })
        pct_str = "  ".join(f"LOD{i}={p:5.1f}%" for i, p in enumerate(rows[-1]["percents"]))
        print(f"  OK  {d.name}: {total:>12,} splats  |  {pct_str}")
    return rows


def write_csv(rows: list[dict], out_path: Path, max_lods: int) -> None:
    header = ["scan", "total_splats"]
    for i in range(max_lods):
        header += [f"lod{i}_count", f"lod{i}_pct"]
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            row = [r["scan"], r["total"]]
            for i in range(max_lods):
                if i < len(r["counts"]):
                    row += [r["counts"][i], f"{r['percents'][i]:.3f}"]
                else:
                    row += ["", ""]
            w.writerow(row)
    print(f"  Wrote {out_path}")


def plot_mean_bar(rows: list[dict], max_lods: int, out_path: Path) -> None:
    """Bar chart: mean % per LOD, with min-max range as error bars."""
    pct_matrix = np.full((len(rows), max_lods), np.nan)
    for r_i, r in enumerate(rows):
        for l_i, p in enumerate(r["percents"]):
            pct_matrix[r_i, l_i] = p

    means = np.nanmean(pct_matrix, axis=0)
    mins = np.nanmin(pct_matrix, axis=0)
    maxs = np.nanmax(pct_matrix, axis=0)
    err_lo = means - mins
    err_hi = maxs - means

    fig, ax = plt.subplots()
    x = np.arange(max_lods)
    colors = [LOD_COLORS[i % len(LOD_COLORS)] for i in range(max_lods)]
    bars = ax.bar(x, means, yerr=[err_lo, err_hi], capsize=6,
                  color=colors, edgecolor="black", linewidth=0.7,
                  error_kw={"ecolor": "#333", "elinewidth": 1.2})

    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{m:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"LOD {i}" for i in range(max_lods)])
    ax.set_ylabel("Share of total splats (%)")
    ax.set_title(f"LOD point-count distribution — mean across {len(rows)} scan(s)")
    ax.set_ylim(0, max(100, maxs.max() + 10))
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_per_scan_stack(rows: list[dict], max_lods: int, out_path: Path) -> None:
    """Stacked bar — one bar per scan — to show variance behind the mean."""
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(rows) + 4), 5))
    bottoms = np.zeros(len(rows))
    x = np.arange(len(rows))
    for l_i in range(max_lods):
        heights = np.array([
            r["percents"][l_i] if l_i < len(r["percents"]) else 0.0
            for r in rows
        ])
        ax.bar(x, heights, bottom=bottoms,
               color=LOD_COLORS[l_i % len(LOD_COLORS)],
               edgecolor="white", linewidth=0.5,
               label=f"LOD {l_i}")
        bottoms += heights

    ax.set_xticks(x)
    ax.set_xticklabels([r["scan"] for r in rows], rotation=30, ha="right")
    ax.set_ylabel("Share of total splats (%)")
    ax.set_title("Per-scan LOD distribution")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=max_lods)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Wrote {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="One or more scan folders / search roots")
    ap.add_argument("--out", default=str(HERE / "lod_distribution_out"),
                    help="Output directory (default: tests/lod_distribution_out)")
    args = ap.parse_args()

    plt.rcParams.update(REPORT_STYLE)

    scan_dirs: list[Path] = []
    for p in args.paths:
        root = Path(p).expanduser().resolve()
        if not root.exists():
            print(f"  WARNING: path does not exist: {root}")
            continue
        scan_dirs.extend(find_scan_folders(root))

    # Deduplicate while preserving order
    seen = set()
    scan_dirs = [d for d in scan_dirs if not (d in seen or seen.add(d))]

    if not scan_dirs:
        print("No scan folders containing data.bin + index.bin were found.")
        return 1

    print(f"Found {len(scan_dirs)} scan folder(s):")
    rows = collect(scan_dirs)
    if not rows:
        print("No usable scans (all index.bin files failed to parse).")
        return 1

    max_lods = max(len(r["counts"]) for r in rows)

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(rows, out_dir / "lod_distribution.csv", max_lods)
    plot_mean_bar(rows, max_lods, out_dir / "lod_mean_bar.png")
    plot_per_scan_stack(rows, max_lods, out_dir / "lod_per_scan_stack.png")

    # Headline numbers for the report caption
    pct_matrix = np.full((len(rows), max_lods), np.nan)
    for r_i, r in enumerate(rows):
        for l_i, p in enumerate(r["percents"]):
            pct_matrix[r_i, l_i] = p
    means = np.nanmean(pct_matrix, axis=0)

    print("\n=== Summary ===")
    print(f"Scans analysed: {len(rows)}")
    for i, m in enumerate(means):
        print(f"  LOD {i}: mean = {m:.2f}%")
    if max_lods >= 2:
        print(f"  LOD 0 alone: {means[0]:.2f}%   |   LOD 1+ combined: {100 - means[0]:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
