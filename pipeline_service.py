"""
pipeline_service.py — HTTP wrapper around ``run_pipeline.py``.

Purpose
-------
The commercial platform's processing service does not import this codebase
directly — it speaks HTTP. This module exposes the pipeline as a small REST
API so the backend can POST a scan and poll for the merged ``_rooms.json``
without ever interacting with the questionnaire CLI.

Endpoints
---------
``POST /jobs``                Submit a scan. Returns ``{job_id, status}``.
``GET  /jobs/{job_id}``       Job status + summary (no room geometry).
``GET  /jobs/{job_id}/results`` Full merged ``_rooms.json`` payload (done jobs).
``GET  /health``              Liveness probe.

Run
---
::

    pip install -r requirements-service.txt
    uvicorn pipeline_service:app --host 0.0.0.0 --port 8000

Local smoke test
----------------
::

    curl -X POST http://localhost:8000/jobs \\
         -H "Content-Type: application/json" \\
         -d '{"file_path": "/mnt/c/scans/office.ply", "start_from": "preprocess"}'
    curl http://localhost:8000/jobs/<id>
    curl http://localhost:8000/jobs/<id>/results

Execution model
---------------
Each job runs as an ``asyncio`` subprocess of ``python run_pipeline.py
--input ... --start-from ...``. Crashes are isolated from the API server.
Job state lives in-process (dict) — fine for a single-replica deployment;
swap for Redis when horizontal scaling is needed.

Concurrency caveat
------------------
``run_pipeline.py`` overwrites ``<scan_root>/result/`` each run. If two jobs
target the same input root concurrently the later one wins. The platform
should serialize jobs per scan root if this matters.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

# Make sibling modules importable when uvicorn launches us as a top-level app.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from pipeline_paths import RunPaths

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


# ── Request / response schemas ──────────────────────────────────────────────

StartFrom = Literal["preprocess", "ransac", "region"]
JobStatus = Literal["queued", "running", "done", "failed"]
RegionMode = Literal["bottleneck_off", "bottleneck_on", "watershed"]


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
    file_path: str = Field(
        ...,
        description="Absolute path on the server's filesystem. For start_from="
                    "'preprocess' a raw scan; 'ransac' a *_preprocessed.ply; "
                    "'region' an existing run folder.",
    )
    start_from: StartFrom = "preprocess"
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


class JobResultsResponse(JobStatusResponse):
    # The merged rooms.json content — matches the schema produced by
    # pipeline_paths.merge_rooms_json.
    data: Optional[dict[str, Any]] = None


# ── In-memory job store ─────────────────────────────────────────────────────

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = asyncio.Lock()


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Result-path computation ─────────────────────────────────────────────────

def _expected_result_path(req: JobRequest) -> str:
    """Compute where ``_publish_results`` will write the merged ``_rooms.json``.

    For preprocess/ransac entries, ``RunPaths.for_new_run`` mirrors what
    ``run_pipeline.py`` does to derive the scan root. For ``region``, the
    input *is* a run folder — we resolve it via ``from_run_folder`` instead.
    """
    if req.start_from == "region":
        paths = RunPaths.from_run_folder(req.file_path)
    else:
        paths = RunPaths.for_new_run(req.file_path)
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


def _build_command(job_id: str, req: JobRequest) -> list[str]:
    cmd = [
        sys.executable,
        os.path.join(_ROOT, "run_pipeline.py"),
        "--input", req.file_path,
        "--start-from", req.start_from,
    ]
    params_path = _write_params_file(job_id, req.options)
    if params_path:
        cmd += ["--params", params_path]
    return cmd


# ── Background job runner ───────────────────────────────────────────────────

async def _run_job(job_id: str, req: JobRequest) -> None:
    """Execute the pipeline subprocess and update the job record.

    All updates to ``_JOBS[job_id]`` go through ``_JOBS_LOCK`` so HTTP handlers
    always observe a consistent record even mid-run.
    """
    async with _JOBS_LOCK:
        _JOBS[job_id]["status"] = "running"
        _JOBS[job_id]["started_at"] = _utcnow()
    started_mono = time.monotonic()

    cmd = _build_command(job_id, req)
    try:
        expected_result = _expected_result_path(req)
    except Exception as e:
        # ``from_run_folder`` can raise on malformed paths.
        async with _JOBS_LOCK:
            _JOBS[job_id].update(
                status="failed",
                error=f"could not resolve result path: {e!r}",
                completed_at=_utcnow(),
                processing_seconds=round(time.monotonic() - started_mono, 3),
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
    completed = _utcnow()

    if returncode != 0:
        async with _JOBS_LOCK:
            _JOBS[job_id].update(
                status="failed",
                error=f"run_pipeline.py exited with code {returncode}. "
                      f"See {log_path}.",
                completed_at=completed,
                processing_seconds=elapsed,
            )
        return

    if not os.path.isfile(expected_result):
        async with _JOBS_LOCK:
            _JOBS[job_id].update(
                status="failed",
                error=f"pipeline finished but no result at {expected_result}. "
                      f"See {log_path}.",
                completed_at=completed,
                processing_seconds=elapsed,
            )
        return

    try:
        with open(expected_result) as f:
            data = json.load(f)
    except Exception as e:
        async with _JOBS_LOCK:
            _JOBS[job_id].update(
                status="failed",
                error=f"could not parse result JSON ({expected_result}): {e!r}",
                completed_at=completed,
                processing_seconds=elapsed,
            )
        return

    async with _JOBS_LOCK:
        _JOBS[job_id].update(
            status="done",
            completed_at=completed,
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


# ── FastAPI application ─────────────────────────────────────────────────────

app = FastAPI(
    title="3D Geodata Pipeline Service",
    description=(
        "HTTP wrapper around run_pipeline.py. The platform's processing "
        "service POSTs a scan, then polls for the merged rooms.json."
    ),
    version="0.1.0",
)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness probe. Returns the pipeline root and current job count."""
    async with _JOBS_LOCK:
        n_jobs = len(_JOBS)
        running = sum(1 for j in _JOBS.values() if j["status"] == "running")
    return {
        "status": "ok",
        "pipeline_root": _ROOT,
        "jobs_total": n_jobs,
        "jobs_running": running,
    }


@app.post("/jobs", response_model=JobStatusResponse,
          status_code=status.HTTP_202_ACCEPTED)
async def submit_job(req: JobRequest) -> JobStatusResponse:
    """Submit a new pipeline job. Returns 202 + job_id; work is asynchronous."""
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
            "status": "queued",
            "submitted_at": submitted,
            "request": req.model_dump(),
        }

    # Fire and forget — the task lives in the running event loop.
    asyncio.create_task(_run_job(job_id, req))

    return JobStatusResponse(
        job_id=job_id, status="queued", submitted_at=submitted,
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
async def delete_job(job_id: str) -> None:
    """Remove a job record from memory. Does not delete pipeline output files."""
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
