"""
density_check.py — Point Cloud Density Pre-Check
=================================================
Fast, lightweight density analysis BEFORE the full preprocessing pipeline.
Reads point counts from file headers (no full cloud load) so the user can
abort early if the cloud is too dense — avoiding wasted preprocessing time.

When thresholds are exceeded, displays a styled terminal warning box and
prompts the user to continue or abort.

Metrics checked:
  - Total point count (header-based, instant for all formats)
  - Spatial density in pts/m² (computed from bounding box; available for
    LAS/LAZ from header and LCC from a quick XYZ-only read)

Research basis (spatial density):
  - RANSAC: parameter sensitivity changes with density (Yanagisawa 2013)
  - DBSCAN: global eps/MinPts degrade with non-uniform local density
  - Sweet spot after downsampling: 50–200 pts/m²
  - Diminishing returns above ~500 pts/m²
"""

import os
import re
import numpy as np
from typing import Optional


# ═══════════════════════════════════════════════════════════════
#  ANSI styling constants
# ═══════════════════════════════════════════════════════════════

_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_YELLOW = "\033[33m"
_CYAN   = "\033[36m"
_WHITE  = "\033[97m"
_GREEN  = "\033[32m"
_RED    = "\033[31m"
_RESET  = "\033[0m"

_ANSI_RE = re.compile(r'\033\[[0-9;]*m')


def _visible_len(text: str) -> int:
    """Length of text excluding ANSI escape sequences."""
    return len(_ANSI_RE.sub('', text))


def _fmt(n: int) -> str:
    """Format integer with thousand separators."""
    return f"{n:,}"


#  Fast point-count extractors (header-based, no full load)
def _count_ply(path: str) -> int:
    """Parse vertex count from PLY ASCII header (no full load)."""
    with open(path, 'rb') as f:
        for raw_line in f:
            line = raw_line.decode('ascii', errors='ignore').strip()
            if line.startswith('element vertex'):
                return int(line.split()[-1])
            if line == 'end_header':
                break
    raise ValueError("Could not parse vertex count from PLY header")


def _count_las(path: str) -> int:
    """Read point count from LAS/LAZ header via laspy."""
    import laspy
    with laspy.open(path) as f:
        return f.header.point_count


def _count_lcc(path: str) -> int:
    """Compute splat count from data.bin file size (32 bytes per splat)."""
    scan_dir = os.path.dirname(os.path.abspath(path))
    data_bin = os.path.join(scan_dir, "data.bin")
    if not os.path.isfile(data_bin):
        raise FileNotFoundError(f"data.bin not found in {scan_dir}")
    return os.path.getsize(data_bin) // 32


_COUNT_DISPATCH = {
    '.ply': _count_ply,
    '.las': _count_las,
    '.laz': _count_las,
    '.lcc': _count_lcc,
}


def _get_point_count(path: str) -> Optional[int]:
    """Fast point count from file header. Returns None for unknown formats."""
    ext = os.path.splitext(path)[1].lower()
    fn = _COUNT_DISPATCH.get(ext)
    return fn(path) if fn else None



#  Spatial density (only computed when needed)
def _density_las(path: str) -> Optional[float]:
    """Spatial density from LAS/LAZ header bounding box (pts/m²)."""
    try:
        import laspy
        with laspy.open(path) as f:
            h = f.header
            count = h.point_count
            bbox = np.array([
                h.x_max - h.x_min,
                h.y_max - h.y_min,
                h.z_max - h.z_min,
            ])
        dims = sorted(bbox)
        area = dims[1] * dims[2]          # two largest = floor footprint
        return count / area if area > 0.01 else None
    except Exception:
        return None


def _density_lcc(path: str) -> Optional[float]:
    """Spatial density by reading only XYZ positions from LCC data.bin."""
    try:
        scan_dir = os.path.dirname(os.path.abspath(path))
        data_bin = os.path.join(scan_dir, "data.bin")
        dt = np.dtype([('xyz', '<f4', (3,)), ('_skip', 'V20')])
        records = np.fromfile(data_bin, dtype=dt)
        xyz = records['xyz'].astype(np.float64)
        finite = np.isfinite(xyz).all(axis=1)
        xyz = xyz[finite]
        if len(xyz) < 10:
            return None
        bbox = xyz.max(axis=0) - xyz.min(axis=0)
        dims = sorted(bbox)
        area = dims[1] * dims[2]
        return len(xyz) / area if area > 0.01 else None
    except Exception:
        return None


def _get_spatial_density(path: str) -> Optional[float]:
    """Compute spatial density (pts/m²). Returns None if unavailable."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.las', '.laz'):
        return _density_las(path)
    elif ext == '.lcc':
        return _density_lcc(path)
    return None                            # PLY: no fast bbox available


#  Styled terminal warning box
def _build_warning_box(
    filename: str,
    point_count: int,
    count_threshold: int,
    count_exceeded: bool,
    spatial_density: Optional[float],
    density_threshold: Optional[float],
    density_exceeded: bool,
) -> str:
    """Render a professional, box-drawn terminal warning."""

    BOX_W = 62                             # inner width between ║ bars
    Y, B, C, W, D, G, R, RST = (
        _YELLOW, _BOLD, _CYAN, _WHITE, _DIM, _GREEN, _RED, _RESET,
    )

    def row(content: str = "") -> str:
        pad = BOX_W - _visible_len(content)
        return f"{Y}║{RST}{content}{' ' * max(pad, 0)}{Y}║{RST}"

    # ── Truncate long filenames ──
    if len(filename) > 44:
        filename = "..." + filename[-41:]

    lines = [
        f"{Y}╔{'═' * BOX_W}╗{RST}",
        row(),
        row(f"  {B}{Y}⚠  POINT CLOUD DENSITY WARNING{RST}"),
        row(),
        f"{Y}╟{'─' * BOX_W}╢{RST}",
        row(),
        row(f"  {D}File:{RST}       {B}{W}{filename}{RST}"),
    ]

    # ── Point count ──
    if count_exceeded:
        ratio = point_count / count_threshold
        clr = f"{R}{B}" if ratio > 2.0 else f"{Y}{B}"
        lines.append(row(
            f"  {D}Points:{RST}     {clr}{_fmt(point_count)}{RST}"
            f"  {D}(threshold: {_fmt(count_threshold)}){RST}"
        ))
        lines.append(row(
            f"  {D}Excess:{RST}     {Y}+{_fmt(point_count - count_threshold)}"
            f" points ({ratio:.1f}× threshold){RST}"
        ))
    else:
        lines.append(row(
            f"  {D}Points:{RST}     {G}{_fmt(point_count)}{RST}"
            f"  {D}(within threshold){RST}"
        ))

    # ── Spatial density ──
    if spatial_density is not None:
        d_str = f"{spatial_density:,.0f} pts/m²"
        if density_exceeded:
            lines.append(row(
                f"  {D}Density:{RST}    {Y}{B}{d_str}{RST}"
                f"  {D}(threshold: {density_threshold:,.0f} pts/m²){RST}"
            ))
        else:
            lines.append(row(f"  {D}Density:{RST}    {G}{d_str}{RST}"))

    lines += [
        row(),
        f"{Y}╟{'─' * BOX_W}╢{RST}",
        row(),
        row(f"  {Y}High point density may reduce accuracy in downstream{RST}"),
        row(f"  {Y}stages: RANSAC plane detection, DBSCAN clustering,{RST}"),
        row(f"  {Y}and wall detection.{RST}"),
        row(),
        row(f"  {C}Suggestions: Increase voxel_size in PreprocessingConfig for{RST}"),
        row(f"  {C}more aggressive downsampling, or reduce the input{RST}"),
        row(f"  {C}cloud before loading.{RST}"),
        row(),
        f"{Y}╚{'═' * BOX_W}╝{RST}",
    ]

    return '\n'.join(lines)


#  Public API
def check_cloud_density(file_path: str, config, interactive: bool = True) -> bool:
    """
    Pre-check point cloud density before preprocessing begins.

    Returns True to proceed with preprocessing, False to abort.
    Skips silently when density_check_enabled is False or format
    is unrecognized.  In non-interactive mode, warnings are printed
    but the function always returns True (pipeline continues).
    """
    if not config.density_check_enabled:
        return True

    # ── Fast: header-based point count ──
    try:
        point_count = _get_point_count(file_path)
    except Exception as e:
        print(f"  {_DIM}Density check skipped ({e}){_RESET}")
        return True

    if point_count is None:
        return True

    count_exceeded = point_count > config.max_point_count

    # ── Spatial density: only compute when needed ──
    spatial_density = None
    density_exceeded = False

    need_density = count_exceeded or config.max_spatial_density is not None
    if need_density:
        spatial_density = _get_spatial_density(file_path)
        if (spatial_density is not None
                and config.max_spatial_density is not None
                and spatial_density > config.max_spatial_density):
            density_exceeded = True

    # ── Happy path: all within thresholds ──
    if not count_exceeded and not density_exceeded:
        status = f"  {_GREEN}✓{_RESET} Point count: {_fmt(point_count)}"
        if spatial_density is not None:
            status += f"  |  Density: {spatial_density:,.0f} pts/m²"
        status += f"  {_DIM}(within thresholds){_RESET}"
        print(status)
        return True

    # ── Warning path ──
    warning = _build_warning_box(
        filename=os.path.basename(file_path),
        point_count=point_count,
        count_threshold=config.max_point_count,
        count_exceeded=count_exceeded,
        spatial_density=spatial_density,
        density_threshold=config.max_spatial_density,
        density_exceeded=density_exceeded,
    )
    print(f"\n{warning}\n")

    if not interactive:
        print(f"  {_DIM}Proceeding automatically (auto/params mode).{_RESET}\n")
        return True

    # ── User prompt (default = abort) ──
    try:
        answer = input(
            f"  {_BOLD}Continue with preprocessing? {_YELLOW}[y/N]{_RESET} "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False

    if answer in ('y', 'yes'):
        print(f"  {_DIM}Proceeding with preprocessing...{_RESET}\n")
        return True

    print(f"\n  {_YELLOW}Preprocessing aborted.{_RESET}")
    print(f"  {_DIM}Adjust max_point_count in PreprocessingConfig "
          f"to change the threshold.{_RESET}")
    return False
