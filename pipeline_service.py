"""
pipeline_service.py — HTTP wrapper around ``run_pipeline.py``.

Purpose
-------
The commercial platform's processing service does not import this codebase
directly — it speaks HTTP. This module exposes the pipeline as a small REST
API so the backend can submit a scan and either poll for the merged
``_rooms.json`` (dev/local mode) or receive a callback when processing is
complete (production blob mode).

Two integration modes coexist
-----------------------------
* **Local-path mode** — ``POST /jobs`` accepts an absolute ``file_path`` on
  the service's own filesystem. No auth, no Azure. Useful for development
  and the SERVICE.md smoke test. The job result is exposed via
  ``GET /jobs/{id}/results``.

* **Blob mode (production)** — ``POST /hooks/new-segmentation-job`` accepts
  a ``{type, container, prefix, file, ...}`` envelope identical in shape to
  what the Potree conversion service receives. The pipeline downloads the
  scan from Azure Blob Storage, runs all four stages, uploads
  ``<base>_rooms.json`` back to ``{container}/{prefix}/``, deletes the
  source blob, and POSTs a callback to ``${MAIN_BACKEND_ENDPOINT}/
  segmentation-service/hooks/on-end``. Mirrors the Potree contract so
  ``amp2-backend`` integrates with us the same way it integrates with Potree.

Endpoints
---------
``POST /hooks/new-segmentation-job``  Submit a scan via Azure blob path. Auth.
``POST /jobs``                        Submit a scan via local path. No auth.
``GET  /jobs/{job_id}``               Job status (both modes).
``GET  /jobs/{job_id}/results``       Merged ``_rooms.json`` (both modes).
``DELETE /jobs/{job_id}``             Drop a finished job from memory.
``GET  /health``                      Liveness probe (Azure + callback status).
``GET  /queue/info``                  Job counts by state. Auth.
``GET  /``                            Service name + version. No auth.

Run
---
::

    pip install -r requirements.txt
    uvicorn pipeline_service:app --host 0.0.0.0 --port 8000

Execution model
---------------
Each job runs as an ``asyncio`` subprocess of ``python run_pipeline.py
--input ... --start-from ...``. Crashes are isolated from the API server.
Job state lives in-process (dict) — fine for a single-replica deployment;
swap for Redis when horizontal scaling is needed.

Concurrency caveat
------------------
``run_pipeline.py`` overwrites ``<scan_root>/result/`` each run. In blob mode
each job uses a unique temp dir keyed by ``job_id``, so concurrent jobs are
isolated locally. However, two jobs sharing the same ``{container}/{prefix}``
will race on the destination blob — the later upload overwrites the earlier
``_rooms.json``. The platform should serialize jobs per ``{container, prefix}``
pair if that matters.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
import shutil
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal, Optional

# Make sibling modules importable when uvicorn launches us as a top-level app.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from azure_blob import (
    AzureBlobConfigError,
    BlobNotFound,
    BlobStorage,
    join_blob_path,
)
from main_backend import (
    CallbackError,
    callback_configured,
    send_job_end_signal,
)
from pipeline_paths import RunPaths

_log = logging.getLogger("pipeline_service")

# Param keys that ``run_pipeline.py`` knows how to consume via ``--params``.
# Mirrors ``_PARAM_KEYS`` in run_pipeline.py — keep in sync if that list grows.
_PARAM_KEYS = {
    "voxel_size", "std_multiplier", "consistency_threshold",
    "region_growing_mode",
}

# Where per-job subprocess stdout/stderr is captured. Service deployments
# can mount this for live tailing.
_SERVICE_LOG_DIR = os.path.join(_ROOT, ".service_logs")
os.makedirs(_SERVICE_LOG_DIR, exist_ok=True)

# Where blob-mode downloads/intermediates live. One subdir per job.
# Layout matches Potree's: ``./temp/storage/{container}/{job_id}/``.
_BLOB_TEMP_ROOT = os.path.join(_ROOT, "temp", "storage")


# ── Request / response schemas ──────────────────────────────────────────────

StartFrom = Literal["preprocess", "ransac", "region"]
JobStatus = Literal["queued", "running", "done", "failed"]
RegionMode = Literal["bottleneck_off", "bottleneck_on", "watershed"]
BlobInputType = Literal["las", "laz", "lcc"]


class ProcessingOptions(BaseModel):
    """Knobs the platform may override per job. ``None`` = pipeline default."""

    region_growing_mode: RegionMode = Field(
        "bottleneck_off",
        description="Room splitter. Matches SegmentationConfig defaults.",
    )
    voxel_size: Optional[float] = Field(
        None, description="Override voxel size in metres. None = strategy default."
    )
    std_multiplier: Optional[float] = Field(
        None, description="SOR std multiplier. Do not set below 1.7 (strips ceilings)."
    )
    consistency_threshold: Optional[float] = Field(
        None, description="Normal consistency threshold (0–1)."
    )


class JobRequest(BaseModel):
    """Local-path job submission (dev mode)."""

    file_path: str = Field(
        ...,
        description="Absolute path on the server's filesystem. For start_from="
                    "'preprocess' a raw scan; 'ransac' a *_preprocessed.ply; "
                    "'region' an existing run folder.",
    )
    start_from: StartFrom = "preprocess"
    options: ProcessingOptions = Field(default_factory=ProcessingOptions)


class BlobJobRequest(BaseModel):
    """Blob-mode submission. Extra fields are preserved verbatim so the
    backend's passthrough data (project IDs, user IDs, etc.) round-trips
    through to the on-end callback — same convention Potree uses."""

    model_config = ConfigDict(extra="allow")

    type: BlobInputType = Field(
        ..., description="Input file format. One of 'las', 'laz', 'lcc'."
    )
    container: str = Field(..., min_length=1)
    prefix: str = Field("", description="Folder path inside the container.")
    file: str = Field(..., min_length=1)
    options: ProcessingOptions = Field(default_factory=ProcessingOptions)


class JobSummary(BaseModel):
    n_storeys: int
    total_rooms: int
    total_area_m2: float


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    submitted_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    processing_seconds: Optional[float] = None
    error: Optional[str] = None
    run_folder: Optional[str] = None
    result_path: Optional[str] = None
    summary: Optional[JobSummary] = None
    # Blob-mode only fields (omitted for local-mode jobs).
    mode: Optional[Literal["local", "blob"]] = None
    uploaded_blob: Optional[str] = None
    uploaded_pngs: Optional[list[str]] = None
    warning: Optional[str] = None


class JobResultsResponse(JobStatusResponse):
    # The merged rooms.json content — matches the schema produced by
    # pipeline_paths.merge_rooms_json.
    data: Optional[dict[str, Any]] = None


# ── In-memory job store ─────────────────────────────────────────────────────

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = asyncio.Lock()


# ── Concurrency cap ─────────────────────────────────────────────────────────
#
# Bounds how many pipeline subprocesses run at once. Each ``run_pipeline.py``
# subprocess itself fans out across all CPU cores (a ``ProcessPoolExecutor``
# per storey in ``ransac/run.py``), so without this cap N concurrent jobs
# spawn N × all-cores workers and thrash the host into OOM. Excess jobs wait
# on the semaphore — local-mode jobs stay in their advertised ``queued`` state
# until a slot frees; blob-mode jobs may overlap their Azure download (I/O)
# and then wait here for a compute slot. Configurable via
# ``PIPELINE_MAX_CONCURRENT_JOBS``; defaults to 1 (fully serialized — the safe
# default for the single-replica, all-cores-per-job deployment model).

def _max_concurrent_jobs() -> int:
    raw = os.environ.get("PIPELINE_MAX_CONCURRENT_JOBS", "1").strip()
    try:
        n = int(raw)
    except ValueError:
        _log.warning(
            "Invalid PIPELINE_MAX_CONCURRENT_JOBS=%r; defaulting to 1", raw
        )
        return 1
    if n < 1:
        _log.warning(
            "PIPELINE_MAX_CONCURRENT_JOBS=%d < 1; clamping to 1", n
        )
        return 1
    return n


_MAX_CONCURRENT_JOBS = _max_concurrent_jobs()

# One semaphore per event loop. Created lazily inside the running loop rather
# than at import time: a single module-level ``asyncio.Semaphore`` reused
# across loops raises "bound to a different event loop" (hit by test harnesses
# that spin a fresh loop per request). In production there is exactly one loop,
# so this registry holds exactly one entry.
_JOB_SEMAPHORES: dict[Any, asyncio.Semaphore] = {}


def _job_semaphore() -> asyncio.Semaphore:
    """Get-or-create the concurrency semaphore bound to the running loop."""
    loop = asyncio.get_running_loop()
    sem = _JOB_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_MAX_CONCURRENT_JOBS)
        _JOB_SEMAPHORES[loop] = sem
    return sem


# ── Finished-job retention ──────────────────────────────────────────────────
#
# The in-memory ``_JOBS`` store would otherwise grow without bound — every
# submitted job stays resident until a manual DELETE. A background reaper
# (started by the app lifespan) evicts *finished* jobs (``done`` / ``failed``)
# once they are older than ``JOB_RETENTION_SECONDS``, and hard-caps the number
# of retained finished jobs at ``MAX_FINISHED_JOBS`` (oldest evicted first).
# ``queued`` / ``running`` jobs are never evicted. NOTE: this bounds memory; it
# does NOT make job state survive a process restart — see SERVICE.md for the
# persistence caveat (in-flight jobs are lost on restart).

def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        _log.warning("Invalid %s=%r; using default %d", name, raw, default)
        return default


_JOB_RETENTION_SECONDS = _int_env("JOB_RETENTION_SECONDS", 3600)
_MAX_FINISHED_JOBS = _int_env("MAX_FINISHED_JOBS", 1000)
_REAPER_INTERVAL_SECONDS = 60

_FINISHED_STATES = ("done", "failed")


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_ms() -> int:
    return int(time.time() * 1000)


# ── Auth ────────────────────────────────────────────────────────────────────
#
# Two checks, applied to protected routes:
#   1. Bearer token from ``APP_API_KEY`` (fails closed if unconfigured).
#   2. IP whitelist from ``APP_WHITELISTED_IPS`` (permissive if unconfigured —
#      matches Potree's WhitelistedIPsGuard behavior).
#
# Auth applies to ``/hooks/*``, ``/health``, ``/queue/info``. The local-path
# ``/jobs*`` routes are left unauthenticated for dev use — SERVICE.md already
# warns operators to put them behind a reverse proxy if exposed.


def _check_api_key(authorization: Optional[str]) -> None:
    expected = os.environ.get("APP_API_KEY", "").strip()
    if not expected:
        # Fail closed: if the operator didn't set a key, refuse all protected
        # traffic rather than allowing anonymous access.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "APP_API_KEY is not configured on the pipeline service.",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Forbidden")
    token = authorization[len("Bearer "):].strip()
    if token != expected:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Forbidden")


def _check_ip_whitelist(request: Request) -> None:
    raw = os.environ.get("APP_WHITELISTED_IPS", "").strip()
    if not raw:
        return  # Not configured → permissive (matches Potree default).
    allowed = {ip.strip() for ip in raw.split(",") if ip.strip()}
    client_ip = request.client.host if request.client else None
    if client_ip not in allowed:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Forbidden")


def _protected(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    _check_ip_whitelist(request)
    _check_api_key(authorization)


# ── Blob storage singleton ──────────────────────────────────────────────────

_blob_storage: Optional[BlobStorage] = None
_blob_storage_error: Optional[str] = None


def _get_blob_storage() -> BlobStorage:
    """Lazy-init the BlobServiceClient. Cached for the process lifetime."""
    global _blob_storage, _blob_storage_error
    if _blob_storage is not None:
        return _blob_storage
    try:
        _blob_storage = BlobStorage()
        _blob_storage_error = None
        return _blob_storage
    except AzureBlobConfigError as e:
        _blob_storage_error = str(e)
        raise


# ── Result-path computation ─────────────────────────────────────────────────

def _expected_result_path(file_path: str, start_from: StartFrom) -> str:
    """Compute where ``_publish_results`` will write the merged ``_rooms.json``.

    For preprocess/ransac entries, ``RunPaths.for_new_run`` mirrors what
    ``run_pipeline.py`` does to derive the scan root. For ``region``, the
    input *is* a run folder — we resolve it via ``from_run_folder`` instead.
    """
    if start_from == "region":
        paths = RunPaths.from_run_folder(file_path)
    else:
        paths = RunPaths.for_new_run(file_path)
    return paths.merged_rooms_json


# ── Subprocess command building ─────────────────────────────────────────────

def _write_params_file(job_id: str, opts: ProcessingOptions) -> Optional[str]:
    """Write a ``_pipeline_params.json`` for this job if any option is set.

    Returns the file path, or ``None`` if no overrides were supplied (in which
    case the pipeline runs in AUTO mode with bracket defaults).
    """
    raw = opts.model_dump(exclude_none=True)
    # Filter to keys ``run_pipeline.py`` actually consumes.
    payload = {k: v for k, v in raw.items() if k in _PARAM_KEYS}
    if not payload:
        return None
    path = os.path.join(_SERVICE_LOG_DIR, f"{job_id}_params.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def _build_command(
    job_id: str,
    file_path: str,
    start_from: StartFrom,
    options: ProcessingOptions,
) -> list[str]:
    cmd = [
        sys.executable,
        os.path.join(_ROOT, "run_pipeline.py"),
        "--input", file_path,
        "--start-from", start_from,
    ]
    params_path = _write_params_file(job_id, options)
    if params_path:
        cmd += ["--params", params_path]
    return cmd


# ── Pipeline subprocess runner ──────────────────────────────────────────────

async def _execute_pipeline(
    job_id: str,
    file_path: str,
    start_from: StartFrom,
    options: ProcessingOptions,
) -> None:
    """Acquire a compute slot, then run the pipeline subprocess.

    Thin gate around ``_execute_pipeline_inner`` so the concurrency cap covers
    both local- and blob-mode flows at the single point where the heavyweight
    subprocess is spawned. Blob downloads happen before this call and so are
    free to overlap; only the CPU-bound pipeline runs are bounded.
    """
    async with _job_semaphore():
        await _execute_pipeline_inner(job_id, file_path, start_from, options)


async def _execute_pipeline_inner(
    job_id: str,
    file_path: str,
    start_from: StartFrom,
    options: ProcessingOptions,
) -> None:
    """Run the pipeline subprocess and update ``_JOBS[job_id]``.

    Sets ``status=running`` on entry, ``status=done|failed`` on exit. Always
    populates ``processing_seconds`` and ``completed_at``. On success,
    populates ``run_folder``, ``result_path``, ``summary``, ``_result_data``.

    Shared by both local-mode and blob-mode flows. Callers that need the
    download/upload wrapping use ``_run_blob_job``.
    """
    async with _JOBS_LOCK:
        _JOBS[job_id]["status"] = "running"
        if not _JOBS[job_id].get("started_at"):
            _JOBS[job_id]["started_at"] = _utcnow()
        if not _JOBS[job_id].get("started_ms"):
            _JOBS[job_id]["started_ms"] = _now_ms()
    started_mono = time.monotonic()

    cmd = _build_command(job_id, file_path, start_from, options)
    try:
        expected_result = _expected_result_path(file_path, start_from)
    except Exception as e:
        # ``from_run_folder`` can raise on malformed paths.
        await _mark_failed(
            job_id,
            f"could not resolve result path: {e!r}",
            started_mono,
        )
        return

    log_path = os.path.join(_SERVICE_LOG_DIR, f"{job_id}.log")
    # Open the log in **binary** mode so the subprocess can dup() its fd and
    # write raw UTF-8 bytes through it without going through Python's text
    # encoding layer. This is critical on Windows: without this, the pipe
    # defaults to cp1252 and pipeline output like `●` (U+25CF, used in
    # pipeline_ui.py) raises UnicodeEncodeError, aborting the pipeline with
    # exit code 1 even though the actual processing logic is fine.
    with open(log_path, "wb") as log_f:
        header = (
            f"# command: {' '.join(cmd)}\n"
            f"# expected result: {expected_result}\n\n"
        ).encode("utf-8")
        log_f.write(header)
        log_f.flush()

        # Force the subprocess to emit UTF-8 on stdout/stderr regardless of
        # the host's locale. ``PYTHONIOENCODING`` covers Python's standard
        # streams; ``PYTHONUTF8=1`` enables Python 3.7+ UTF-8 mode globally
        # (locale, filesystem encoding, defaults). Together they make rich's
        # Unicode output survive the pipe on Windows hosts.
        env = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8":       "1",
        }

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=log_f,
            stderr=asyncio.subprocess.STDOUT,
            cwd=_ROOT,
            env=env,
        )
        returncode = await proc.wait()

    elapsed = round(time.monotonic() - started_mono, 3)

    if returncode != 0:
        await _mark_failed(
            job_id,
            f"run_pipeline.py exited with code {returncode}. See {log_path}.",
            started_mono,
            elapsed_override=elapsed,
        )
        return

    if not os.path.isfile(expected_result):
        await _mark_failed(
            job_id,
            f"pipeline finished but no result at {expected_result}. See {log_path}.",
            started_mono,
            elapsed_override=elapsed,
        )
        return

    try:
        with open(expected_result) as f:
            data = json.load(f)
    except Exception as e:
        await _mark_failed(
            job_id,
            f"could not parse result JSON ({expected_result}): {e!r}",
            started_mono,
            elapsed_override=elapsed,
        )
        return

    async with _JOBS_LOCK:
        _JOBS[job_id].update(
            status="done",
            completed_at=_utcnow(),
            finished_ms=_now_ms(),
            processing_seconds=elapsed,
            run_folder=_resolve_run_folder(expected_result),
            result_path=expected_result,
            summary={
                "n_storeys":     int(data.get("n_storeys", 0)),
                "total_rooms":   int(data.get("total_rooms", 0)),
                "total_area_m2": float(data.get("total_area_m2", 0.0)),
            },
            _result_data=data,
        )


async def _mark_failed(
    job_id: str,
    reason: str,
    started_mono: float,
    *,
    elapsed_override: Optional[float] = None,
) -> None:
    """Centralized failure transition. Used by every error branch."""
    elapsed = (
        elapsed_override
        if elapsed_override is not None
        else round(time.monotonic() - started_mono, 3)
    )
    async with _JOBS_LOCK:
        _JOBS[job_id].update(
            status="failed",
            error=reason,
            completed_at=_utcnow(),
            finished_ms=_now_ms(),
            processing_seconds=elapsed,
        )


async def _run_local_job(job_id: str, req: JobRequest) -> None:
    """Local-mode entry point: pipeline runs straight on ``req.file_path``."""
    await _execute_pipeline(job_id, req.file_path, req.start_from, req.options)


# ── Blob-mode runner ────────────────────────────────────────────────────────

async def _run_blob_job(job_id: str, parsed: BlobJobRequest) -> None:
    """Blob-mode flow: download → run → upload → delete source → callback.

    The callback fires in ``finally`` so the platform is notified of both
    successes and failures, including download/upload failures. The pipeline
    subprocess itself is reused via ``_execute_pipeline``.
    """
    container = parsed.container
    prefix = parsed.prefix or ""
    file_name = parsed.file
    source_blob = join_blob_path(prefix, file_name)
    base, _ext = os.path.splitext(os.path.basename(file_name))
    result_blob = join_blob_path(prefix, f"{base}_rooms.json")

    job_dir = os.path.join(_BLOB_TEMP_ROOT, container, job_id)
    local_file = os.path.join(job_dir, os.path.basename(file_name))

    # Set the "started" markers up front so the callback's ``startedOn``
    # includes the download phase, and so polled status reflects activity
    # even during a long download.
    started_mono = time.monotonic()
    async with _JOBS_LOCK:
        _JOBS[job_id]["status"] = "running"
        _JOBS[job_id]["started_at"] = _utcnow()
        _JOBS[job_id]["started_ms"] = _now_ms()

    try:
        # Storage client — fail fast and clearly if the service isn't wired
        # up to Azure at all.
        try:
            storage = await asyncio.to_thread(_get_blob_storage)
        except AzureBlobConfigError as e:
            await _mark_failed(job_id, f"Azure storage unavailable: {e}", started_mono)
            return

        # 1. Download source blob.
        try:
            await asyncio.to_thread(
                storage.download_to_file, container, source_blob, local_file
            )
        except BlobNotFound as e:
            # Use the exact phrasing the Potree service uses so the backend's
            # error parser (if any) can match across services.
            await _mark_failed(job_id, str(e), started_mono)
            return
        except Exception as e:
            await _mark_failed(
                job_id, f"Azure download error: {e!r}", started_mono,
            )
            return

        # 2. Run the pipeline against the downloaded file. _execute_pipeline
        #    updates _JOBS in place. On failure it sets status=failed; on
        #    success it sets status=done and populates result_path.
        await _execute_pipeline(
            job_id, local_file, "preprocess", parsed.options,
        )

        async with _JOBS_LOCK:
            job_status = _JOBS[job_id]["status"]
            result_path = _JOBS[job_id].get("result_path")

        if job_status != "done" or not result_path:
            # Pipeline failed; _execute_pipeline already recorded the reason.
            return

        # 3. Upload the merged rooms.json under <base>_rooms.json.
        try:
            await asyncio.to_thread(
                storage.upload_from_file,
                container, result_blob, result_path,
            )
        except Exception as e:
            await _mark_failed(
                job_id,
                f"Azure upload of result failed: {e!r}",
                started_mono,
            )
            return

        async with _JOBS_LOCK:
            _JOBS[job_id]["uploaded_blob"] = join_blob_path(container, result_blob)

        # 3b. Upload room map PNGs alongside the JSON. These are best-effort:
        #     the rooms.json is the contract, the PNGs are a visual aid for
        #     end users. Any upload failure is logged and surfaced via the
        #     ``warning`` field, but does NOT fail the job.
        result_dir = os.path.dirname(result_path)
        png_paths = sorted(glob.glob(os.path.join(result_dir, "*.png")))
        uploaded_pngs: list[str] = []
        png_failures: list[str] = []
        for local_png in png_paths:
            png_name = os.path.basename(local_png)
            png_blob = join_blob_path(prefix, png_name)
            try:
                await asyncio.to_thread(
                    storage.upload_from_file,
                    container, png_blob, local_png,
                )
                uploaded_pngs.append(join_blob_path(container, png_blob))
            except Exception as e:
                _log.warning(
                    "Job %s: failed to upload PNG %s: %r", job_id, png_name, e,
                )
                png_failures.append(f"{png_name}: {e!r}")

        async with _JOBS_LOCK:
            _JOBS[job_id]["uploaded_pngs"] = uploaded_pngs
            if png_failures:
                existing = _JOBS[job_id].get("warning")
                msg = f"Some room map PNGs failed to upload: {png_failures}"
                _JOBS[job_id]["warning"] = (
                    f"{existing}; {msg}" if existing else msg
                )

        # 4. Delete the source blob. A failure here is non-fatal — the rooms
        #    JSON is already in Azure and the platform has its result.
        try:
            await asyncio.to_thread(
                storage.delete_if_exists, container, source_blob,
            )
        except Exception as e:
            _log.warning(
                "Job %s: result uploaded but source delete failed: %r", job_id, e,
            )
            async with _JOBS_LOCK:
                _JOBS[job_id]["warning"] = (
                    f"Result uploaded but source delete failed: {e!r}"
                )
    finally:
        # Cleanup local temp regardless of outcome — never leak per-job dirs.
        try:
            await asyncio.to_thread(shutil.rmtree, job_dir, ignore_errors=True)
        except Exception as e:
            _log.warning("Tempdir cleanup failed for job %s: %r", job_id, e)

        # Emit on-end callback. Errors are logged but never re-raised — the
        # job result itself is in Azure and is unaffected.
        try:
            await _emit_callback(job_id)
        except Exception as e:
            _log.error(
                "Callback for job %s failed and was dropped: %r", job_id, e,
            )


async def _emit_callback(job_id: str) -> None:
    """Send the on-end signal for ``job_id``. Uses the snapshot at call time."""
    async with _JOBS_LOCK:
        snapshot = dict(_JOBS[job_id])

    data = snapshot.get("request_data") or {}
    status_str = (
        "completed" if snapshot.get("status") == "done" else "failed"
    )
    await send_job_end_signal(
        job_id=job_id,
        status=status_str,
        data=data,
        added_on_ms=snapshot.get("submitted_ms"),
        started_on_ms=snapshot.get("started_ms"),
        finished_on_ms=snapshot.get("finished_ms"),
        failed_reason=snapshot.get("error"),
    )


# ── Run-folder resolution (shared) ──────────────────────────────────────────

def _resolve_run_folder(result_path: str) -> Optional[str]:
    """Best-effort: locate the timestamped run folder that produced ``result_path``.

    ``_publish_results`` writes a ``.run_timestamp`` marker into ``result/``
    alongside the merged JSON. We read that to reconstruct ``run_<ts>/``.
    Returns ``None`` if the marker is missing or the folder no longer exists —
    callers should treat ``run_folder`` as advisory, not authoritative.
    """
    result_dir = os.path.dirname(result_path)
    scan_root = os.path.dirname(result_dir)
    marker = os.path.join(result_dir, ".run_timestamp")
    if not os.path.isfile(marker):
        return None
    try:
        with open(marker) as f:
            ts = f.read().strip()
    except OSError:
        return None
    # New layout: ``<root>/run_<ts>/``.
    candidate = os.path.join(scan_root, f"run_{ts}")
    if os.path.isdir(candidate):
        return candidate
    # Legacy layout: ``<root>/<base>/Run_<ts>/`` — try to find it.
    base = os.path.basename(result_path).replace("_rooms.json", "")
    legacy = os.path.join(scan_root, base, f"Run_{ts}")
    if os.path.isdir(legacy):
        return legacy
    return None


# ── Finished-job reaper ─────────────────────────────────────────────────────

async def _evict_finished_jobs(now_ms: Optional[int] = None) -> int:
    """Run one retention sweep over ``_JOBS``. Returns the number evicted.

    Evicts finished jobs that are older than the retention window, then — if
    still over the cap — evicts the oldest finished jobs until at the cap.
    Never touches ``queued`` / ``running`` jobs. Safe to call concurrently
    (holds ``_JOBS_LOCK``).
    """
    if now_ms is None:
        now_ms = _now_ms()
    ttl_ms = _JOB_RETENTION_SECONDS * 1000

    async with _JOBS_LOCK:
        finished = [
            (jid, j) for jid, j in _JOBS.items()
            if j.get("status") in _FINISHED_STATES
        ]

        to_evict: set[str] = set()
        # 1. TTL expiry. Jobs without a ``finished_ms`` (shouldn't happen for a
        #    finished job) are left alone rather than evicted on a guess.
        for jid, j in finished:
            fin = j.get("finished_ms")
            if fin is not None and now_ms - fin > ttl_ms:
                to_evict.add(jid)

        # 2. Hard cap on the survivors (oldest finished evicted first).
        survivors = [(jid, j) for jid, j in finished if jid not in to_evict]
        if len(survivors) > _MAX_FINISHED_JOBS:
            survivors.sort(key=lambda kv: kv[1].get("finished_ms") or 0)
            overflow = len(survivors) - _MAX_FINISHED_JOBS
            for jid, _ in survivors[:overflow]:
                to_evict.add(jid)

        for jid in to_evict:
            del _JOBS[jid]

    return len(to_evict)


async def _reaper_loop() -> None:
    """Periodically evict expired finished jobs until cancelled."""
    while True:
        try:
            await asyncio.sleep(_REAPER_INTERVAL_SECONDS)
            n = await _evict_finished_jobs()
            if n:
                _log.info("Job reaper evicted %d finished job(s)", n)
        except asyncio.CancelledError:
            break
        except Exception as e:  # pragma: no cover - defensive; keep the loop alive
            _log.error("Job reaper sweep failed: %r", e)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Start the background reaper for the app's lifetime, stop it on shutdown."""
    reaper = asyncio.create_task(_reaper_loop())
    try:
        yield
    finally:
        reaper.cancel()
        try:
            await reaper
        except asyncio.CancelledError:
            pass


# ── FastAPI application ─────────────────────────────────────────────────────

app = FastAPI(
    title="3D Geodata Pipeline Service",
    description=(
        "HTTP wrapper around run_pipeline.py. Two integration modes: a local "
        "file_path API for development, and an Azure-backed /hooks/* API "
        "for production integration with amp2-backend."
    ),
    version="0.2.0",
    lifespan=_lifespan,
)


# ── Public routes ───────────────────────────────────────────────────────────

@app.get("/")
async def root() -> dict[str, str]:
    """Public probe. Returns the service identity. No auth."""
    return {"name": app.title, "version": app.version}


# ── Protected: health + queue ──────────────────────────────────────────────

@app.get("/health", dependencies=[Depends(_protected)])
async def health() -> dict[str, Any]:
    """Health check with storage and callback configuration status."""
    async with _JOBS_LOCK:
        n_jobs = len(_JOBS)
        running = sum(1 for j in _JOBS.values() if j["status"] == "running")

    # Storage probe — cheap account-level call.
    storage_info: dict[str, Any] = {"status": "down"}
    try:
        storage = await asyncio.to_thread(_get_blob_storage)
        await asyncio.to_thread(storage.service_ping)
        storage_info = {"status": "up"}
    except AzureBlobConfigError as e:
        storage_info = {"status": "down", "reason": str(e)}
    except Exception as e:
        storage_info = {"status": "down", "reason": f"{e!r}"}

    return {
        "status": "ok",
        "pipeline_root": _ROOT,
        "jobs_total": n_jobs,
        "jobs_running": running,
        "max_concurrent_jobs": _MAX_CONCURRENT_JOBS,
        "job_retention_seconds": _JOB_RETENTION_SECONDS,
        "max_finished_jobs": _MAX_FINISHED_JOBS,
        "info": {
            "storage": storage_info,
            "callback": {
                "configured": callback_configured(),
            },
        },
    }


@app.get("/queue/info", dependencies=[Depends(_protected)])
async def queue_info() -> dict[str, int]:
    """Job counts by state. Matches the Potree service's response shape."""
    async with _JOBS_LOCK:
        active = sum(
            1 for j in _JOBS.values() if j["status"] in ("queued", "running")
        )
        completed = sum(1 for j in _JOBS.values() if j["status"] == "done")
        failed = sum(1 for j in _JOBS.values() if j["status"] == "failed")
    return {"active": active, "completed": completed, "failed": failed}


# ── Protected: blob-mode hook ───────────────────────────────────────────────

@app.post(
    "/hooks/new-segmentation-job",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(_protected)],
)
async def new_segmentation_job(req: BlobJobRequest) -> str:
    """Queue a new blob-mode segmentation job.

    Returns 200 with a plain-text body matching the Potree service contract.
    The actual work runs in the background; completion is signalled via the
    on-end callback.
    """
    # Fail fast if Azure isn't reachable. We don't want to accept a job that
    # we can't possibly serve.
    try:
        await asyncio.to_thread(_get_blob_storage)
    except AzureBlobConfigError as e:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            f"Pipeline service is not configured for Azure blob storage: {e}",
        )

    job_id = uuid.uuid4().hex
    submitted_at = _utcnow()
    submitted_ms = _now_ms()
    async with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "mode": "blob",
            "status": "queued",
            "submitted_at": submitted_at,
            "submitted_ms": submitted_ms,
            # The full validated payload (including extra passthrough fields)
            # — echoed back to the backend in the on-end callback under
            # ``data``. Matches Potree's behavior of round-tripping the
            # original submission.
            "request_data": req.model_dump(),
        }

    asyncio.create_task(_run_blob_job(job_id, req))

    return "New segmentation job was added to the queue"


# ── Unauthenticated: local-mode routes (dev / smoke tests) ─────────────────

@app.post(
    "/jobs",
    response_model=JobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_job(req: JobRequest) -> JobStatusResponse:
    """Submit a new pipeline job by local file path. Returns 202 + job_id."""
    # Validate the input path before accepting — fail fast on bad requests
    # rather than after queueing.
    if req.start_from == "region":
        if not os.path.isdir(req.file_path):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"start_from='region' requires a directory, not found: {req.file_path}",
            )
    else:
        if not os.path.isfile(req.file_path):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"file_path not found: {req.file_path}",
            )

    job_id = uuid.uuid4().hex
    submitted = _utcnow()
    async with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "mode": "local",
            "status": "queued",
            "submitted_at": submitted,
            "submitted_ms": _now_ms(),
            "request": req.model_dump(),
        }

    # Fire and forget — the task lives in the running event loop.
    asyncio.create_task(_run_local_job(job_id, req))

    return JobStatusResponse(
        job_id=job_id, status="queued", submitted_at=submitted, mode="local",
    )


def _to_status_response(job: dict[str, Any]) -> JobStatusResponse:
    summary = job.get("summary")
    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        submitted_at=job["submitted_at"],
        started_at=job.get("started_at"),
        completed_at=job.get("completed_at"),
        processing_seconds=job.get("processing_seconds"),
        error=job.get("error"),
        run_folder=job.get("run_folder"),
        result_path=job.get("result_path"),
        summary=JobSummary(**summary) if summary else None,
        mode=job.get("mode"),
        uploaded_blob=job.get("uploaded_blob"),
        uploaded_pngs=job.get("uploaded_pngs"),
        warning=job.get("warning"),
    )


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str) -> JobStatusResponse:
    async with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"Unknown job: {job_id}")
        snapshot = dict(job)
    return _to_status_response(snapshot)


@app.get("/jobs/{job_id}/results", response_model=JobResultsResponse)
async def get_results(job_id: str) -> JobResultsResponse:
    async with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"Unknown job: {job_id}")
        snapshot = dict(job)

    if snapshot["status"] == "failed":
        # Surface the error in the same shape as a successful result so the
        # client can inspect ``error`` and ``status`` uniformly.
        base = _to_status_response(snapshot)
        return JobResultsResponse(**base.model_dump(), data=None)

    if snapshot["status"] != "done":
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Job {job_id} is not done yet (status: {snapshot['status']})",
        )

    base = _to_status_response(snapshot)
    return JobResultsResponse(
        **base.model_dump(),
        data=snapshot.get("_result_data"),
    )


@app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_job(job_id: str):
    """Remove a job record from memory. Does not delete pipeline output files.

    No ``-> None`` return annotation on purpose: a 204 response must not carry a
    body, and some FastAPI versions (e.g. 0.115.x) synthesize a response model
    from the return annotation and then assert-fail at import time ("Status code
    204 must not have a response body"). Omitting it keeps this route importable
    across the supported FastAPI range.
    """
    async with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"Unknown job: {job_id}")
        if job["status"] == "running":
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f"Cannot delete running job {job_id}; let it finish or "
                f"add a cancel endpoint.",
            )
        del _JOBS[job_id]
