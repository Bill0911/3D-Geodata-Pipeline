"""
Contract tests for pipeline_service.py.

These tests verify the HTTP shape (status codes, response bodies, lifecycle
transitions) without actually running the heavy 3D pipeline. The subprocess
call inside ``_run_local_job`` is monkeypatched with a stub that fabricates a
realistic merged ``_rooms.json`` so the post-completion path can be exercised.

Requires
--------
    fastapi  uvicorn  httpx  pytest

Run
---
    pytest tests/test_pipeline_service.py -v
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Skip the whole module if FastAPI isn't installed (service deps are optional).
fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient

# Ensure pipeline root is on sys.path so the service module imports cleanly.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pipeline_service


# ── Helpers ─────────────────────────────────────────────────────────────────

def _make_fake_rooms_json(path: Path, n_storeys: int = 1, n_rooms: int = 3,
                          total_area: float = 84.2) -> None:
    """Write a minimal merged _rooms.json mirroring merge_rooms_json's schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "scan_name": "fake_scan",
        "run_timestamp": "2026-05-12_10-00-00",
        "n_storeys": n_storeys,
        "total_rooms": n_rooms,
        "total_area_m2": total_area,
        "storeys": [
            {
                "storey_index": i + 1,
                "height_range": [0.0, 2.5],
                "n_rooms": n_rooms // n_storeys,
                "area_m2": total_area / n_storeys,
                "rooms": [
                    {"room_id": j, "area_m2": (total_area / n_storeys) / max(1, n_rooms // n_storeys),
                     "height_min": 0.0, "height_max": 2.5}
                    for j in range(n_rooms // n_storeys)
                ],
            }
            for i in range(n_storeys)
        ],
    }
    with open(path, "w") as f:
        json.dump(payload, f)


@pytest.fixture
def fake_scan(tmp_path: Path) -> Path:
    """A throwaway .ply file the service can validate as ``file_path``."""
    scan = tmp_path / "fake_scan.ply"
    scan.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
    return scan


@pytest.fixture(autouse=True)
def clear_jobs_between_tests():
    """Each test starts with an empty in-memory job store."""
    pipeline_service._JOBS.clear()
    yield
    pipeline_service._JOBS.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(pipeline_service.app)


def _wait_for_status(client: TestClient, job_id: str, target: str,
                     timeout_s: float = 5.0) -> dict:
    """Poll GET /jobs/{id} until ``status == target`` or timeout."""
    import time as _time
    deadline = _time.monotonic() + timeout_s
    while _time.monotonic() < deadline:
        r = client.get(f"/jobs/{job_id}")
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] == target:
            return body
        _time.sleep(0.05)
    raise AssertionError(
        f"Job {job_id} never reached {target!r}; last body: {body}"
    )


# ── liveness probes ─────────────────────────────────────────────────────────

def test_root_returns_name_and_version(client: TestClient):
    """``GET /`` is the public, unauthenticated liveness probe."""
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert "name" in body
    assert "version" in body


def test_health_requires_auth(client: TestClient, monkeypatch):
    """``GET /health`` is auth-protected. Without ``APP_API_KEY`` set, the
    server fails closed with 503; with it set, anonymous access is 403."""
    monkeypatch.delenv("APP_API_KEY", raising=False)
    assert client.get("/health").status_code == 503

    monkeypatch.setenv("APP_API_KEY", "test-secret")
    assert client.get("/health").status_code == 403


def test_health_returns_ok_with_auth(client: TestClient, monkeypatch):
    """With a valid bearer the health route returns ``status=ok``. Azure is
    unreachable in tests, so ``info.storage.status`` is ``down`` — but the
    overall service status remains ``ok`` (storage is reported as a
    dependency, not gating)."""
    monkeypatch.setenv("APP_API_KEY", "test-secret")
    r = client.get("/health", headers={"Authorization": "Bearer test-secret"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert "pipeline_root" in body
    assert body["jobs_total"] == 0
    assert body["jobs_running"] == 0
    assert body["info"]["storage"]["status"] in ("up", "down")


# ── /jobs validation ────────────────────────────────────────────────────────

def test_submit_rejects_missing_file(client: TestClient):
    r = client.post("/jobs", json={
        "file_path": "/nonexistent/scan.ply",
        "start_from": "preprocess",
    })
    assert r.status_code == 400
    assert "not found" in r.json()["detail"].lower()


def test_submit_rejects_region_without_directory(client: TestClient,
                                                 fake_scan: Path):
    # fake_scan is a file, not a directory — wrong shape for start_from=region.
    r = client.post("/jobs", json={
        "file_path": str(fake_scan),
        "start_from": "region",
    })
    assert r.status_code == 400


def test_submit_accepts_valid_request(client: TestClient, fake_scan: Path,
                                       monkeypatch):
    # Stub _run_local_job so we don't actually launch the pipeline.
    async def _noop_run(job_id, req):
        pass
    monkeypatch.setattr(pipeline_service, "_run_local_job", _noop_run)

    r = client.post("/jobs", json={
        "file_path": str(fake_scan),
        "start_from": "preprocess",
    })
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued"
    assert body["job_id"]
    assert body["submitted_at"]


def test_submit_unknown_start_from_rejected(client: TestClient, fake_scan: Path):
    r = client.post("/jobs", json={
        "file_path": str(fake_scan),
        "start_from": "INVALID",
    })
    # Pydantic 422 for enum violation
    assert r.status_code == 422


# ── /jobs/{id} lookup ───────────────────────────────────────────────────────

def test_get_unknown_job_returns_404(client: TestClient):
    r = client.get("/jobs/does_not_exist")
    assert r.status_code == 404


def test_results_returns_409_while_running(client: TestClient, fake_scan: Path,
                                            monkeypatch):
    # Make _run_local_job hang so we can observe a 'queued/running' job.
    async def _hang(job_id, req):
        await asyncio.sleep(10)
    monkeypatch.setattr(pipeline_service, "_run_local_job", _hang)

    submit = client.post("/jobs", json={
        "file_path": str(fake_scan), "start_from": "preprocess",
    })
    job_id = submit.json()["job_id"]

    r = client.get(f"/jobs/{job_id}/results")
    assert r.status_code == 409
    assert "not done" in r.json()["detail"].lower()


# ── End-to-end lifecycle (subprocess stubbed) ───────────────────────────────

def test_full_lifecycle_with_stubbed_subprocess(client: TestClient,
                                                 fake_scan: Path,
                                                 tmp_path: Path,
                                                 monkeypatch):
    """Submit → running → done → results. The subprocess is stubbed to
    instantly produce a fake merged JSON in the expected location."""

    # Compute the result path the service will look for, and pre-create the
    # parent dir so the fake "subprocess" can write there.
    from pipeline_paths import RunPaths
    expected = RunPaths.for_new_run(str(fake_scan)).merged_rooms_json

    # Stub asyncio.create_subprocess_exec: writes the fake JSON + marker,
    # then returns a "process" whose .wait() yields exit code 0.
    class _FakeProc:
        async def wait(self):
            _make_fake_rooms_json(Path(expected), n_storeys=1,
                                  n_rooms=4, total_area=120.5)
            # Mimic _publish_results writing the run timestamp marker.
            result_dir = Path(expected).parent
            (result_dir / ".run_timestamp").write_text("2026-05-12_10-00-00\n")
            return 0

    async def _fake_subprocess_exec(*args, **kwargs):
        return _FakeProc()

    monkeypatch.setattr(pipeline_service.asyncio, "create_subprocess_exec",
                         _fake_subprocess_exec)

    # Submit
    r = client.post("/jobs", json={
        "file_path": str(fake_scan), "start_from": "preprocess",
    })
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    # Wait for done
    body = _wait_for_status(client, job_id, "done", timeout_s=5.0)
    assert body["error"] is None
    assert body["summary"]["n_storeys"] == 1
    assert body["summary"]["total_rooms"] == 4
    assert body["summary"]["total_area_m2"] == pytest.approx(120.5)
    assert body["result_path"] == expected
    assert body["processing_seconds"] is not None

    # Results endpoint returns the full payload
    r = client.get(f"/jobs/{job_id}/results")
    assert r.status_code == 200
    results = r.json()
    assert results["status"] == "done"
    assert results["data"]["n_storeys"] == 1
    assert results["data"]["total_rooms"] == 4
    assert len(results["data"]["storeys"]) == 1


def test_subprocess_failure_marks_job_failed(client: TestClient,
                                              fake_scan: Path,
                                              monkeypatch):
    """Non-zero exit code from the pipeline → job 'failed' with error string."""

    class _FailingProc:
        async def wait(self):
            return 1

    async def _fake_subprocess_exec(*args, **kwargs):
        return _FailingProc()

    monkeypatch.setattr(pipeline_service.asyncio, "create_subprocess_exec",
                         _fake_subprocess_exec)

    r = client.post("/jobs", json={
        "file_path": str(fake_scan), "start_from": "preprocess",
    })
    job_id = r.json()["job_id"]

    body = _wait_for_status(client, job_id, "failed", timeout_s=5.0)
    assert body["error"]
    assert "exited with code 1" in body["error"]
    # /results on a failed job returns 200 + data=None (not 409) so callers
    # can read the error message uniformly.
    r = client.get(f"/jobs/{job_id}/results")
    assert r.status_code == 200
    assert r.json()["data"] is None
    assert r.json()["status"] == "failed"


def test_missing_result_file_marks_failed(client: TestClient, fake_scan: Path,
                                           monkeypatch):
    """Pipeline exits 0 but doesn't write _rooms.json → failed."""

    class _SilentProc:
        async def wait(self):
            return 0  # success, but no file written

    async def _fake_subprocess_exec(*args, **kwargs):
        return _SilentProc()

    monkeypatch.setattr(pipeline_service.asyncio, "create_subprocess_exec",
                         _fake_subprocess_exec)

    r = client.post("/jobs", json={
        "file_path": str(fake_scan), "start_from": "preprocess",
    })
    job_id = r.json()["job_id"]
    body = _wait_for_status(client, job_id, "failed", timeout_s=5.0)
    assert "no result at" in body["error"]


# ── Options → params file ───────────────────────────────────────────────────

def test_options_become_params_file(tmp_path: Path):
    """ProcessingOptions with overrides → a params JSON the pipeline can read."""
    opts = pipeline_service.ProcessingOptions(
        region_growing_mode="watershed",
        voxel_size=0.025,
    )
    path = pipeline_service._write_params_file("test_job", opts)
    assert path is not None
    with open(path) as f:
        payload = json.load(f)
    assert payload["region_growing_mode"] == "watershed"
    assert payload["voxel_size"] == 0.025
    # Non-set keys must not be present (lets the pipeline use its own default).
    assert "mad_multiplier" not in payload
    os.remove(path)


def test_build_command_includes_params_when_overrides_present():
    options = pipeline_service.ProcessingOptions(voxel_size=0.03)
    cmd = pipeline_service._build_command(
        "xyz", "/tmp/whatever.ply", "preprocess", options,
    )
    assert "--input" in cmd
    assert "--start-from" in cmd
    assert "preprocess" in cmd
    assert "--params" in cmd  # because voxel_size was overridden


# ── DELETE /jobs/{id} ───────────────────────────────────────────────────────

def test_delete_completed_job(client: TestClient, fake_scan: Path, monkeypatch):
    async def _noop(job_id, req):
        # Mark done synchronously
        pipeline_service._JOBS[job_id]["status"] = "done"
    monkeypatch.setattr(pipeline_service, "_run_local_job", _noop)

    r = client.post("/jobs", json={
        "file_path": str(fake_scan), "start_from": "preprocess",
    })
    job_id = r.json()["job_id"]
    _wait_for_status(client, job_id, "done", timeout_s=2.0)

    r = client.delete(f"/jobs/{job_id}")
    assert r.status_code == 204
    assert client.get(f"/jobs/{job_id}").status_code == 404


def test_cannot_delete_running_job(client: TestClient, fake_scan: Path,
                                    monkeypatch):
    async def _hang(job_id, req):
        pipeline_service._JOBS[job_id]["status"] = "running"
        await asyncio.sleep(10)
    monkeypatch.setattr(pipeline_service, "_run_local_job", _hang)

    r = client.post("/jobs", json={
        "file_path": str(fake_scan), "start_from": "preprocess",
    })
    job_id = r.json()["job_id"]
    # Give the background task a moment to flip to 'running'
    _wait_for_status(client, job_id, "running", timeout_s=2.0)

    r = client.delete(f"/jobs/{job_id}")
    assert r.status_code == 409


# ── Concurrency cap ─────────────────────────────────────────────────────────

def test_concurrency_cap_bounds_in_flight_jobs(monkeypatch):
    """``_execute_pipeline`` must never run more than the configured cap of
    pipeline subprocesses at once, regardless of how many jobs are launched.

    Drives the gate directly (not through HTTP) so the assertion is
    deterministic and independent of the TestClient event-loop lifecycle.
    The inner runner is stubbed to record peak concurrency instead of spawning
    a real subprocess.
    """
    state = {"current": 0, "peak": 0}

    async def _inner(job_id, file_path, start_from, options):
        state["current"] += 1
        state["peak"] = max(state["peak"], state["current"])
        await asyncio.sleep(0.05)  # hold the slot so overlap is observable
        state["current"] -= 1

    monkeypatch.setattr(pipeline_service, "_execute_pipeline_inner", _inner)

    async def _drive(cap: int) -> int:
        # Reset cap + per-loop semaphore registry so a fresh semaphore is
        # created with this cap on the current loop.
        monkeypatch.setattr(pipeline_service, "_MAX_CONCURRENT_JOBS", cap)
        pipeline_service._JOB_SEMAPHORES.clear()
        state["current"] = 0
        state["peak"] = 0
        opts = pipeline_service.ProcessingOptions()
        await asyncio.gather(*(
            pipeline_service._execute_pipeline(
                f"job{i}", "/fake.ply", "preprocess", opts
            )
            for i in range(6)
        ))
        return state["peak"]

    # cap = 1 → fully serialized, never more than one in flight.
    assert asyncio.run(_drive(1)) == 1
    # cap = 3 → exactly three run concurrently when six are launched at once.
    assert asyncio.run(_drive(3)) == 3


# ── Finished-job retention (reaper) ──────────────────────────────────────────

def test_reaper_evicts_expired_finished_jobs(monkeypatch):
    """Finished jobs past the TTL are evicted; recent ones and non-finished
    (queued/running) jobs are always kept."""
    monkeypatch.setattr(pipeline_service, "_JOB_RETENTION_SECONDS", 100)
    monkeypatch.setattr(pipeline_service, "_MAX_FINISHED_JOBS", 1000)
    now = 1_000_000  # ms
    J = pipeline_service._JOBS
    J["old_done"]   = {"job_id": "old_done",   "status": "done",
                       "finished_ms": now - 200_000}   # 200s old > 100s TTL
    J["new_done"]   = {"job_id": "new_done",   "status": "done",
                       "finished_ms": now - 50_000}    # 50s old → keep
    J["old_failed"] = {"job_id": "old_failed", "status": "failed",
                       "finished_ms": now - 500_000}   # evict
    J["running"]    = {"job_id": "running",    "status": "running"}
    J["queued"]     = {"job_id": "queued",     "status": "queued"}

    n = asyncio.run(pipeline_service._evict_finished_jobs(now_ms=now))

    assert n == 2
    assert set(J.keys()) == {"new_done", "running", "queued"}


def test_reaper_caps_retained_finished_jobs(monkeypatch):
    """When over MAX_FINISHED_JOBS, the oldest finished jobs are evicted down
    to the cap; running jobs never count against or fall to the cap."""
    monkeypatch.setattr(pipeline_service, "_JOB_RETENTION_SECONDS", 10**9)  # no TTL expiry
    monkeypatch.setattr(pipeline_service, "_MAX_FINISHED_JOBS", 3)
    now = 1_000_000
    J = pipeline_service._JOBS
    # 5 finished jobs, j0 oldest … j4 newest.
    for i in range(5):
        J[f"j{i}"] = {"job_id": f"j{i}", "status": "done",
                      "finished_ms": now - (5 - i) * 1000}
    J["run"] = {"job_id": "run", "status": "running"}

    n = asyncio.run(pipeline_service._evict_finished_jobs(now_ms=now))

    assert n == 2                                    # 5 finished − cap 3
    assert "j0" not in J and "j1" not in J           # two oldest gone
    assert {"j2", "j3", "j4", "run"} == set(J.keys())


def test_lifespan_starts_and_stops_reaper():
    """Entering/exiting the TestClient context drives the app lifespan, which
    must create and cleanly cancel the background reaper without error."""
    with TestClient(pipeline_service.app) as c:
        assert c.get("/").status_code == 200
