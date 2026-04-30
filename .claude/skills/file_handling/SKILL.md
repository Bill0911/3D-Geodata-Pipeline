---
name: file-handling
description: Point cloud file loading — PLY, LAS/LAZ, and LCC (XGRIDS Gaussian Splatting) format details, binary layout, LOD handling, and color decoding
---

# File Handling Stage

## Overview

Centralized file loading lives in `preprocessing/file_loader.py`. All pipeline stages use this single loader. It dispatches by file extension to format-specific readers and always returns an `open3d.geometry.PointCloud`.

**Entry points:**
- `load_point_cloud(file_path, lod=None)` — universal loader, returns PointCloud
- `load_gaussian_cloud(file_path, lod=None)` — Gaussian-specific, returns (PointCloud, opacities, flatness). The `flatness` array (min-scale / max-scale per splat; 0 = surface pancake, 1 = sphere/noise) feeds the adaptive flatness loop in `GaussianPreprocessingStrategy`. Returns `None` in that slot if the `.lcc` metadata lacks the `scale` attribute.

## Supported Formats

### PLY (`.ply`)
- Loaded via Open3D's native `o3d.io.read_point_cloud()`
- Supports points, colors, normals natively
- No special handling needed — this is the simplest path

### LAS/LAZ (`.las`, `.laz`)
- Loaded via `laspy` (requires `pip install laspy[lazrs]`)
- Extracts XYZ from scaled coordinates
- RGB is optional — LAS files from some scanners are intensity-only
- Color normalization: auto-detects 16-bit (0–65535) vs 8-bit (0–255) ranges
- Prints LAS metadata: point format ID, version, scale factors, offsets

### LCC (`.lcc`) — XGRIDS Lixel Cyber Color

This is a **proprietary binary format** for Gaussian Splatting scans from XGRIDS scanners. The format was reverse-engineered. Key knowledge:

#### Scan Folder Structure
An LCC scan is a folder containing:
```
scan_folder/
├── scene.lcc          # Marker file (referenced by path)
├── data.bin           # All splat data (the actual point cloud)
├── index.bin          # LOD boundaries (optional but usually present)
└── attrs.lcp          # Scene metadata JSON (name, version)
```

The `.lcc` file itself is just a marker — `data.bin` contains the actual data.

#### Binary Layout of `data.bin`

32 bytes per splat, tightly packed:

| Offset | Size | Type | Field |
|--------|------|------|-------|
| 0–11 | 12 bytes | 3 × float32 | XYZ position |
| 12–14 | 3 bytes | 3 × uint8 | SH DC color coefficients |
| 15 | 1 byte | uint8 | Opacity (quantized) |
| 16–25 | 10 bytes | 10 × uint8 | Packed scale/rotation (proprietary, cannot decode) |
| 26–31 | 6 bytes | 6 × uint8 | Zero padding |

**Constant:** `BYTES_PER_SPLAT = 32`

#### SH Color Decoding

Colors are stored as Spherical Harmonics DC (zeroth-order) coefficients, not direct RGB:

```
SH_MIN, SH_MAX = -2.0, 6.0
sh_dc = uint8_value / 255.0 * (SH_MAX - SH_MIN) + SH_MIN
x = sh_dc * C0_SH + 0.5        # C0_SH = 0.28209479177387814
rgb = sigmoid(x)                 # 1 / (1 + exp(-clip(x, -20, 20)))
```

This produces float64 RGB values in [0, 1].

#### Opacity Decoding

Opacity is stored as uint8 (0–255) with a **direct linear mapping** to [0, 1]:
```
opacity = uint8_value / 255.0
```

Note: This is NOT logit-space like standard 3DGS implementations. This was determined by analyzing the XGRIDS lcc_to_ply converter.

#### LOD (Level of Detail) System

`index.bin` encodes LOD boundaries. Layout:
- Bytes 0–15: Header (4 × uint32)
- Bytes 16+: LOD entries, 16 bytes each (4 × uint32):
  - `[0]`: chunk count for this LOD
  - `[1]`: sub-chunk count
  - `[2]`: cumulative byte offset (end of this LOD in data.bin)
  - `[3]`: padding (0)

**LOD loading modes:**
- `lod=None` (default): Combine ALL LODs — reads entire data.bin, no points lost. This is the recommended mode for preprocessing.
- `lod=0`: Full resolution only (finest detail)
- `lod=1, 2, ...`: Progressively coarser, fewer points, faster loading

If `index.bin` is missing or unreadable, all splats are loaded as a single block.

#### Non-Finite Point Handling

Some LCC files contain NaN/Inf positions (likely from degenerate splats). The loader automatically filters these and prints a warning.

## Diagnostic Patterns

### "FileNotFoundError: data.bin not found"
- The path passed must point to the `.lcc` file inside the scan folder. The loader finds `data.bin` as a sibling file.
- Verify the scan folder structure: `data.bin` must be in the same directory as the `.lcc` file.

### "WARNING: data.bin size is not a clean multiple of 32"
- Trailing bytes are ignored. This can happen with corrupted or partially-written scans. The data before the trailing bytes is still valid.

### "Colors look wrong on Gaussian cloud"
- SH decoding uses specific constants (SH_MIN=-2.0, SH_MAX=6.0, C0_SH=0.28209...). If these don't match the LCC version, colors will be off.
- Check `attrs.lcp` for the LCC version — the current decoder was built against v1.0.1.

### "Too many/few points loaded from LCC"
- Check which LOD mode was used. `lod=None` loads ALL LODs combined (maximum points). `lod=0` loads only the finest LOD.
- For preprocessing, always use `lod=None` (the default) to avoid losing points before the pipeline's own downsampling.

### "LAS file has no colors"
- Some LAS files only have intensity, not RGB. The loader handles this gracefully — it prints a message and continues without colors.
- Colors are not required for the pipeline (RANSAC and downstream stages use geometry only).

### "Unsupported format" error
- Supported: `.ply`, `.las`, `.laz`, `.lcc`
- Extension matching is case-insensitive
- The error message lists all supported formats
