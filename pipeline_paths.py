"""
pipeline_paths.py — single source of truth for the pipeline output layout.

Two layouts coexist:

NEW layout (created by current pipeline runs)
---------------------------------------------
::

    <root>/                                  input folder
    ├── <input>.<ext>                        raw input (untouched)
    ├── result/                              user-facing artifacts (overwritten per run)
    │   ├── <base>_rooms.json                merged across all storeys
    │   ├── <base>_room_map.png              (single-storey)
    │   ├── <base>_storey_<N>_room_map.png   (multi-storey, one per floor)
    │   └── .run_timestamp                   marker — which run produced these files
    └── run_<timestamp>/                     one folder per pipeline invocation
        ├── _pipeline_params.json
        ├── _multistorey_meta.npy            (multi-storey only)
        ├── logs/                            cross-storey logs
        │   ├── preprocessing.log
        │   ├── normal_quality_check.log
        │   ├── storey_detection.log
        │   ├── ransac.log                   (single-storey only)
        │   ├── clustering.log               (single-storey only)
        │   ├── region_growing.log
        │   └── watershed_gate_trace.log     (single-storey only)
        ├── stages/                          stage-scoped intermediates
        │   ├── preprocessing/
        │   │   └── <base>_preprocessed.ply
        │   ├── ransac/                      (single-storey only)
        │   ├── clustering/                  (single-storey only)
        │   └── region_growing/              per-storey rooms.json scratch
        └── storey_<N>/                      (multi-storey only)
            ├── logs/{ransac,clustering}.log
            └── stages/{ransac,clustering}/...

LEGACY layout (existing run folders before this refactor)
---------------------------------------------------------
::

    <root>/                                  input folder
    ├── <input>.<ext>
    ├── <input>_preprocessed.ply             flat next to raw
    ├── preprocessing.log, etc.              flat
    └── <base>/                              cloud folder
        └── Run_<timestamp>/                 flat — all artifacts side by side
            ├── *_floor.ply, *_walls.ply, ..., *_plane_models.npy
            ├── *_walls_cleaned.ply, *_full_segmented.ply, ...
            ├── *_rooms.json, *_room_map.png
            └── ransac.log, clustering.log, watershed_gate_trace.log

The auxiliary functions ``stage_dir`` / ``logs_dir`` give the four stage modules
a small, layout-agnostic API: pass the run folder, get the directory where a
stage's outputs live. Stages don't need to know whether they're operating on a
new or legacy run folder.

The ``RunPaths`` class is for the orchestrator, which needs the complete view
(merged JSON path, result/ dir, multi-storey storey iteration, etc.).
"""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional


# ── Layout detection (function-level API used by stage modules) ─────────────

# Stage names recognised by ``stage_dir``. Mirrors the four pipeline stages.
_STAGE_NAMES = {"preprocessing", "ransac", "clustering", "region_growing"}


def is_new_layout(run_folder: str) -> bool:
    """``True`` if ``run_folder`` follows the new layout (has ``stages/``)."""
    return os.path.isdir(os.path.join(run_folder, "stages"))


def stage_dir(run_folder: str, stage: str, *, create: bool = True) -> str:
    """Resolve where a given stage's outputs live inside ``run_folder``.

    For a new-layout run folder this is ``<run_folder>/stages/<stage>/``.
    For a legacy run folder it's ``<run_folder>`` itself (flat).

    The directory is ``os.makedirs``-ed when ``create`` is true (default), so
    callers can pass the result straight to ``open()``.
    """
    if stage not in _STAGE_NAMES:
        raise ValueError(f"Unknown stage {stage!r} (expected one of {_STAGE_NAMES})")
    if is_new_layout(run_folder):
        path = os.path.join(run_folder, "stages", stage)
    else:
        path = run_folder
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def logs_dir(run_folder: str, *, create: bool = True) -> str:
    """Resolve where stage log files live inside ``run_folder``.

    For new layout: ``<run_folder>/logs/``. For legacy: the run folder itself.
    """
    if is_new_layout(run_folder) or os.path.isdir(os.path.join(run_folder, "logs")):
        path = os.path.join(run_folder, "logs")
    else:
        path = run_folder
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def result_dir(root_dir: str, *, create: bool = True) -> str:
    """Top-level user-facing ``result/`` folder under the input root."""
    path = os.path.join(root_dir, "result")
    if create:
        os.makedirs(path, exist_ok=True)
    return path


# ── Per-storey path bundle ───────────────────────────────────────────────────

@dataclass
class StoreyPaths:
    """Path accessors for one storey within a ``RunPaths``.

    ``storey_index == 0`` denotes a single-storey scan with no per-storey
    subfolder. ``>= 1`` denotes a specific storey of a multi-storey scan.
    """

    parent: "RunPaths"
    storey_index: int = 0

    # ── Identity ────────────────────────────────────────────────────────

    @property
    def base_name(self) -> str:
        """Filename prefix used for this storey's artifacts.

        Single-storey:   ``<base>``
        Multi-storey:    ``<base>_storey_<N>``
        """
        if self.storey_index == 0:
            return self.parent.base
        return f"{self.parent.base}_storey_{self.storey_index}"

    # ── Anchor folders ──────────────────────────────────────────────────

    @property
    def storey_root(self) -> str:
        """Directory anchoring this storey's stages/logs subfolders.

        For single-storey new runs this is the run folder itself. For
        multi-storey new runs it's ``<run>/storey_<N>/``. For legacy runs
        it's the corresponding ``Run_<ts>`` folder.
        """
        if self.parent.layout == "legacy":
            return self.parent._legacy_storey_run_dir(self.storey_index)
        if self.storey_index == 0:
            return self.parent.run_dir
        return os.path.join(self.parent.run_dir, f"storey_{self.storey_index}")

    @property
    def ransac_dir(self) -> str:
        return self._stage_dir("ransac")

    @property
    def clustering_dir(self) -> str:
        return self._stage_dir("clustering")

    @property
    def logs_dir(self) -> str:
        if self.parent.layout == "legacy":
            return self.storey_root
        return os.path.join(self.storey_root, "logs")

    def _stage_dir(self, stage: str) -> str:
        if self.parent.layout == "legacy":
            return self.storey_root
        return os.path.join(self.storey_root, "stages", stage)

    # ── RANSAC artifacts ────────────────────────────────────────────────

    def floor_ply(self) -> str:
        return os.path.join(self.ransac_dir, f"{self.base_name}_floor.ply")

    def ceiling_ply(self) -> str:
        return os.path.join(self.ransac_dir, f"{self.base_name}_ceiling.ply")

    def walls_ply(self) -> str:
        return os.path.join(self.ransac_dir, f"{self.base_name}_walls.ply")

    def rest_ply(self) -> str:
        return os.path.join(self.ransac_dir, f"{self.base_name}_rest.ply")

    def segmented_ply(self) -> str:
        return os.path.join(self.ransac_dir, f"{self.base_name}_segmented.ply")

    def plane_models_npy(self) -> str:
        return os.path.join(self.ransac_dir, f"{self.base_name}_plane_models.npy")

    # ── Clustering artifacts ────────────────────────────────────────────

    def walls_cleaned_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_walls_cleaned.ply")

    def rest_clustered_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_rest_clustered.ply")

    def noise_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_noise.ply")

    def full_segmented_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_full_segmented.ply")

    def structural_clean_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_structural_clean.ply")

    def structural_filled_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_structural_filled.ply")

    def furniture_removed_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_furniture_removed.ply")

    def reclaimed_doors_walls_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_reclaimed_doors_walls.ply")

    def doors_removed_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_doors_removed.ply")

    def gap_fill_only_ply(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_gap_fill_only.ply")

    def cluster_labels_npy(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_cluster_labels.npy")

    def classification_npy(self) -> str:
        return os.path.join(self.clustering_dir, f"{self.base_name}_classification.npy")

    # ── Region-growing artifacts ────────────────────────────────────────

    def intermediate_rooms_json(self) -> str:
        """Per-storey rooms.json scratch path.

        For new layout, every storey's JSON is written to the run-level
        ``stages/region_growing/`` directory; the orchestrator merges them
        into ``result/<base>_rooms.json`` after all storeys complete. For
        legacy layout, it stays beside the storey's other artifacts.
        """
        if self.parent.layout == "legacy":
            return os.path.join(self.storey_root, f"{self.base_name}_rooms.json")
        return os.path.join(self.parent.region_growing_dir,
                            f"{self.base_name}_rooms.json")

    def room_map_png(self) -> str:
        """Per-storey room_map.png — published directly to ``result/``."""
        if self.parent.layout == "legacy":
            return os.path.join(self.storey_root, f"{self.base_name}_room_map.png")
        if self.storey_index == 0:
            return os.path.join(self.parent.result_dir,
                                f"{self.parent.base}_room_map.png")
        return os.path.join(self.parent.result_dir,
                            f"{self.parent.base}_storey_{self.storey_index}_room_map.png")

    # ── Logs ───────────────────────────────────────────────────────────

    def ransac_log(self) -> str:
        return os.path.join(self.logs_dir, "ransac.log")

    def clustering_log(self) -> str:
        return os.path.join(self.logs_dir, "clustering.log")

    def ransac_bullets_log(self) -> str:
        return os.path.join(self.logs_dir, "_ransac_bullets.log")

    def watershed_gate_trace_log(self) -> str:
        if self.parent.layout == "legacy":
            return os.path.join(self.storey_root, "watershed_gate_trace.log")
        if self.storey_index == 0:
            return os.path.join(self.parent.region_growing_dir,
                                "watershed_gate_trace.log")
        return os.path.join(self.parent.region_growing_dir,
                            f"watershed_gate_trace_storey_{self.storey_index}.log")


# ── Top-level run paths bundle ───────────────────────────────────────────────

@dataclass
class RunPaths:
    """All output paths for one pipeline invocation.

    Construct via ``RunPaths.for_new_run(raw_input_path)`` to start a fresh run,
    or via ``RunPaths.from_run_folder(folder)`` to resume an existing one
    (auto-detects new vs legacy layout).
    """

    root_dir: str
    base: str
    run_timestamp: str
    layout: str = "new"           # "new" | "legacy"
    n_storeys: int = 1
    # For legacy multi-storey, the per-storey Run_<ts> folders aren't
    # always derivable from a single timestamp (they may differ), so the
    # discovered paths are cached here. Index 0 is unused.
    _legacy_runs: List[str] = field(default_factory=list)

    # ── Constructors ────────────────────────────────────────────────────

    @classmethod
    def for_new_run(cls, raw_input_path: str,
                    run_timestamp: Optional[str] = None) -> "RunPaths":
        """Start a fresh run targeting the new layout.

        ``raw_input_path`` may be the raw scan or a ``*_preprocessed.ply``
        (when entering at Stage 2). The ``_preprocessed`` suffix is stripped
        so the on-disk base name stays clean.
        """
        ts = run_timestamp or time.strftime("%Y-%m-%d_%H-%M-%S")
        abspath = os.path.abspath(raw_input_path)
        parent = os.path.dirname(abspath)
        # If the picked file already lives inside a new-layout
        # ``run_<ts>/stages/preprocessing/`` directory, walk up to the
        # scan root so the new run is created as a sibling of the raw
        # input, not nested under the old run.
        if (os.path.basename(parent) == "preprocessing"
                and os.path.basename(os.path.dirname(parent)) == "stages"):
            old_run_dir = os.path.dirname(os.path.dirname(parent))
            root_dir = os.path.dirname(old_run_dir)
        else:
            root_dir = parent
        base = os.path.splitext(os.path.basename(abspath))[0]
        if base.endswith("_preprocessed"):
            base = base[: -len("_preprocessed")]
        return cls(root_dir=root_dir, base=base, run_timestamp=ts,
                   layout="new", n_storeys=1)

    @classmethod
    def from_run_folder(cls, run_folder: str) -> "RunPaths":
        """Resume an existing run by reverse-engineering its layout."""
        run_folder = os.path.abspath(run_folder)
        if is_new_layout(run_folder):
            return cls._from_new_run_folder(run_folder)
        return cls._from_legacy_run_folder(run_folder)

    # ── New-layout reverse engineering ──────────────────────────────────

    @classmethod
    def _from_new_run_folder(cls, run_folder: str) -> "RunPaths":
        root_dir = os.path.dirname(run_folder)
        run_basename = os.path.basename(run_folder)
        ts = run_basename[len("run_"):] if run_basename.startswith("run_") else run_basename
        base = cls._infer_base_from_new_run(run_folder)
        # Detect multi-storey by presence of storey_<N> subdirs
        storey_dirs = sorted(glob.glob(os.path.join(run_folder, "storey_*")))
        n_storeys = len(storey_dirs) if storey_dirs else 1
        return cls(root_dir=root_dir, base=base, run_timestamp=ts,
                   layout="new", n_storeys=n_storeys)

    @staticmethod
    def _infer_base_from_new_run(run_folder: str) -> str:
        # Try single-storey first
        candidates = glob.glob(os.path.join(
            run_folder, "stages", "ransac", "*_floor.ply"))
        if not candidates:
            candidates = glob.glob(os.path.join(
                run_folder, "storey_*", "stages", "ransac", "*_floor.ply"))
        if not candidates:
            # No RANSAC outputs yet — fall back to preprocessing
            candidates = glob.glob(os.path.join(
                run_folder, "stages", "preprocessing", "*_preprocessed.ply"))
            if candidates:
                return os.path.basename(candidates[0]).replace("_preprocessed.ply", "")
            return os.path.basename(os.path.dirname(run_folder))
        base = os.path.basename(candidates[0]).replace("_floor.ply", "")
        if "_storey_" in base:
            base = base.rsplit("_storey_", 1)[0]
        return base

    # ── Legacy-layout reverse engineering ───────────────────────────────

    @classmethod
    def _from_legacy_run_folder(cls, run_folder: str) -> "RunPaths":
        run_basename = os.path.basename(run_folder)
        ts = (run_basename[len("Run_"):] if run_basename.startswith("Run_")
              else run_basename)
        parent = os.path.dirname(run_folder)
        parent_basename = os.path.basename(parent)
        if parent_basename.lower().startswith("storey_"):
            # Legacy multi-storey: <root>/<base>/Storey_<N>/Run_<ts>/
            base_dir = os.path.dirname(parent)
            root_dir = os.path.dirname(base_dir)
            base = os.path.basename(base_dir)
            legacy_runs, n = cls._discover_legacy_storey_runs(base_dir)
            return cls(root_dir=root_dir, base=base, run_timestamp=ts,
                       layout="legacy", n_storeys=n, _legacy_runs=legacy_runs)
        # Legacy single-storey: <root>/<base>/Run_<ts>/
        root_dir = os.path.dirname(parent)
        base = parent_basename
        return cls(root_dir=root_dir, base=base, run_timestamp=ts,
                   layout="legacy", n_storeys=1)

    @staticmethod
    def _discover_legacy_storey_runs(base_dir: str):
        """Return ``(legacy_runs, n_storeys)`` from a legacy multi-storey base.

        ``legacy_runs`` is indexed by storey number (1-based); index 0 is
        an empty placeholder so ``legacy_runs[i]`` works for storey ``i``.
        """
        runs = [""]
        for entry in sorted(os.listdir(base_dir)):
            if not entry.lower().startswith("storey_"):
                continue
            try:
                idx = int(entry.split("_")[-1])
            except ValueError:
                continue
            storey_runs = sorted(glob.glob(os.path.join(base_dir, entry, "Run_*")))
            storey_runs = [r for r in storey_runs if os.path.isdir(r)]
            while len(runs) <= idx:
                runs.append("")
            if storey_runs:
                runs[idx] = storey_runs[-1]
        return runs, max(0, len(runs) - 1)

    # ── Top-level paths ─────────────────────────────────────────────────

    @property
    def run_dir(self) -> str:
        if self.layout == "legacy":
            return os.path.join(self.root_dir, self.base, f"Run_{self.run_timestamp}")
        return os.path.join(self.root_dir, f"run_{self.run_timestamp}")

    @property
    def result_dir(self) -> str:
        return os.path.join(self.root_dir, "result")

    @property
    def stages_dir(self) -> str:
        if self.layout == "legacy":
            return self.run_dir
        return os.path.join(self.run_dir, "stages")

    @property
    def preprocessing_dir(self) -> str:
        if self.layout == "legacy":
            return self.root_dir
        return os.path.join(self.stages_dir, "preprocessing")

    @property
    def region_growing_dir(self) -> str:
        if self.layout == "legacy":
            return self.run_dir
        return os.path.join(self.stages_dir, "region_growing")

    @property
    def logs_dir(self) -> str:
        if self.layout == "legacy":
            # Legacy stage logs sit either in the run folder (ransac.log,
            # clustering.log) or next to the raw input (preprocessing.log).
            # The orchestrator's preprocessing/normal-quality pass wrote
            # to root_dir, so we report that as the canonical legacy logs
            # location for cross-storey logs.
            return self.root_dir
        return os.path.join(self.run_dir, "logs")

    @property
    def preprocessed_ply(self) -> str:
        return os.path.join(self.preprocessing_dir, f"{self.base}_preprocessed.ply")

    @property
    def params_json(self) -> str:
        return os.path.join(self.run_dir, "_pipeline_params.json")

    @property
    def multistorey_meta_npy(self) -> str:
        if self.layout == "legacy":
            return os.path.join(self.root_dir, self.base,
                                f"{self.base}_multistorey_meta.npy")
        return os.path.join(self.run_dir, f"{self.base}_multistorey_meta.npy")

    @property
    def temp_storeys_dir(self) -> str:
        if self.layout == "legacy":
            return os.path.join(self.root_dir, self.base, "_temp_storeys")
        return os.path.join(self.run_dir, "_temp_storeys")

    @property
    def merged_rooms_json(self) -> str:
        return os.path.join(self.result_dir, f"{self.base}_rooms.json")

    @property
    def run_timestamp_marker(self) -> str:
        return os.path.join(self.result_dir, ".run_timestamp")

    def _legacy_storey_run_dir(self, storey_index: int) -> str:
        if self.n_storeys <= 1 or storey_index == 0:
            return self.run_dir
        if storey_index < len(self._legacy_runs) and self._legacy_runs[storey_index]:
            return self._legacy_runs[storey_index]
        return os.path.join(self.root_dir, self.base, f"Storey_{storey_index}",
                            f"Run_{self.run_timestamp}")

    # ── Storey iteration ────────────────────────────────────────────────

    def storey(self, storey_index: int = 0) -> StoreyPaths:
        return StoreyPaths(parent=self, storey_index=storey_index)

    def storeys(self) -> List[StoreyPaths]:
        if self.n_storeys <= 1:
            return [self.storey(0)]
        return [self.storey(i) for i in range(1, self.n_storeys + 1)]

    def storey_run_folders(self) -> List[str]:
        """Per-storey ``run_folder`` paths suitable for ``run_clustering`` /
        ``run_room_segmentation``.

        Single-storey returns ``[run_dir]``. Multi-storey returns each
        ``<run>/storey_<N>/`` (new) or ``<base>/Storey_<N>/Run_<ts>/`` (legacy).
        """
        return [s.storey_root for s in self.storeys()]

    # ── Filesystem skeleton ─────────────────────────────────────────────

    def ensure_run_skeleton(self) -> None:
        """Create the empty folder skeleton for a new run.

        No-op when ``layout == "legacy"`` — legacy runs are not created by
        this code path; they are read-only relics that we resolve.
        """
        if self.layout == "legacy":
            return
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.preprocessing_dir, exist_ok=True)
        # stages/region_growing/ is NOT pre-created here.
        # For single-storey runs it is created on demand by stage_dir() in
        # region_growing.py. For multi-storey runs the dir lives per-storey
        # (storey_N/stages/region_growing/) and must never appear at the
        # top-level run dir.

    def ensure_storey_skeleton(self, storey_index: int) -> None:
        if self.layout == "legacy":
            return
        sp = self.storey(storey_index)
        os.makedirs(sp.ransac_dir, exist_ok=True)
        os.makedirs(sp.clustering_dir, exist_ok=True)
        os.makedirs(sp.logs_dir, exist_ok=True)

    def ensure_result_dir(self) -> None:
        os.makedirs(self.result_dir, exist_ok=True)

    def write_run_timestamp_marker(self) -> None:
        self.ensure_result_dir()
        with open(self.run_timestamp_marker, "w") as f:
            f.write(f"{self.run_timestamp}\n")


# ── Cross-storey rooms.json merger ──────────────────────────────────────────

def merge_rooms_json(per_storey_paths: List[str], *, scan_name: str,
                     run_timestamp: str, output_path: str) -> dict:
    """Merge per-storey ``*_rooms.json`` files into one platform-facing JSON.

    The schema is stable across single- and multi-storey scans — single-storey
    is just a 1-entry ``storeys`` list, so the platform parses one shape.

    Returns the merged dict (also written to ``output_path``).
    """
    storeys_out = []
    total_rooms = 0
    total_area = 0.0
    world_offset = None
    for path in per_storey_paths:
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            data = json.load(f)
        rooms = data.get("rooms", [])
        meta = data.get("metadata", {})
        # All storeys derive from the same preprocessing pass, so they share
        # one centering offset; capture the first one seen for the merged file.
        if world_offset is None and meta.get("world_offset") is not None:
            world_offset = meta["world_offset"]
        # Scrub the storey index/height range from filename if not in JSON
        storey_idx = meta.get("storey_index")
        if storey_idx is None:
            # Fall back to inferring from the filename: <base>_storey_<N>_rooms.json
            stem = os.path.basename(path).replace("_rooms.json", "")
            if "_storey_" in stem:
                try:
                    storey_idx = int(stem.rsplit("_storey_", 1)[1])
                except ValueError:
                    storey_idx = 1
            else:
                storey_idx = 1
        height_range = meta.get("height_range")
        if height_range is None and rooms:
            mins = [r.get("height_min") for r in rooms if r.get("height_min") is not None]
            maxs = [r.get("height_max") for r in rooms if r.get("height_max") is not None]
            if mins and maxs:
                height_range = [min(mins), max(maxs)]
        area_m2 = sum(r.get("area_m2", 0.0) for r in rooms)
        storeys_out.append({
            "storey_index": storey_idx,
            "height_range": height_range,
            "n_rooms": len(rooms),
            "area_m2": round(area_m2, 4),
            "rooms": rooms,
        })
        total_rooms += len(rooms)
        total_area += area_m2

    storeys_out.sort(key=lambda s: s["storey_index"])

    merged = {
        # 2.1: slimmed rooms — only room_id/area_m2/centroid/floor_z/boundary_2d/
        #      holes_2d (+ top-level world_offset). Dropped region_label,
        #      area_grid_m2, area_alpha_m2, is_outdoor, bbox_min/max, width_m,
        #      depth_m, bbox_3d (derivable from boundary_2d+floor_z or internal).
        # 2.0: rooms emit boundary_2d/holes_2d + floor_z (was boundary_3d/holes_3d)
        "schema_version": "2.1",
        "scan_name": scan_name,
        "run_timestamp": run_timestamp,
        "n_storeys": len(storeys_out),
        "total_rooms": total_rooms,
        "total_area_m2": round(total_area, 4),
        # Centering offset already baked into every room coordinate
        # (native = centered + world_offset). Surfaced for backend verification.
        "world_offset": world_offset if world_offset is not None else [0.0, 0.0, 0.0],
        "storeys": storeys_out,
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)
    return merged
