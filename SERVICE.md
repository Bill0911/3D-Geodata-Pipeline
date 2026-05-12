# Pipeline Service — Integration Contract

`pipeline_service.py` is a thin HTTP wrapper around `run_pipeline.py` that lets
the platform's processing service trigger end-to-end scan processing without
talking to the interactive CLI.

This document is the **contract** the backend integrates against. The pipeline
team (us) owns the contract; the backend team (colleagues) owns the calls.

---

## TL;DR

```
Platform → Processing Service → POST /jobs        → pipeline_service.py
                              ← 202 {job_id}
                              → GET  /jobs/{id}/results  (poll)
                              ← 200 {status, summary, data: <_rooms.json>}
```

The service runs `python run_pipeline.py --input … --start-from …` as a
subprocess per job, watches `<scan_root>/result/<base>_rooms.json` for the
final merged JSON, and returns it as the API response.

---

## Run

```bash
pip install -r requirements.txt -r requirements-service.txt
uvicorn pipeline_service:app --host 0.0.0.0 --port 8000
```

Production-style:

```bash
uvicorn pipeline_service:app --host 0.0.0.0 --port 8000 \
        --workers 1 --log-level info
```

> **Workers = 1.** Jobs live in an in-memory dict; multiple workers will see
> independent stores. When you need horizontal scaling, swap `_JOBS` for Redis
> first.

---

## Endpoints

### `GET /health`

Liveness probe. Returns the pipeline root and current job counts. No auth.

```json
{
  "status": "ok",
  "pipeline_root": "/srv/3D-Geodata-Pipeline",
  "jobs_total": 3,
  "jobs_running": 1
}
```

---

### `POST /jobs`  →  `202 Accepted`

Submit a scan for processing. Returns immediately; work runs asynchronously.

**Request body**

```json
{
  "file_path": "/shared/storage/scans/office_floor3.ply",
  "start_from": "preprocess",
  "options": {
    "region_growing_mode": "bottleneck_off",
    "voxel_size": null,
    "mad_multiplier": null,
    "planarity_quantile": null,
    "kdtree_workers": null,
    "max_voxel_points": null
  }
}
```

| Field        | Type     | Required | Notes |
|--------------|----------|----------|-------|
| `file_path`  | string   | yes      | **Absolute path on the service's filesystem.** Must already exist. |
| `start_from` | enum     | yes      | `preprocess` \| `ransac` \| `region` |
| `options`    | object   | no       | Per-job overrides. Any `null` field falls back to the pipeline's bracket/auto default. |

**`start_from` shapes:**

| Value         | `file_path` must be                                   |
|---------------|--------------------------------------------------------|
| `preprocess`  | A raw scan (`.ply`, `.las`, `.laz`, `.lcc`)            |
| `ransac`      | A `*_preprocessed.ply`                                 |
| `region`      | An existing **run folder** (timestamped directory)     |

**Response (202)**

```json
{
  "job_id": "9c7b2f3a8e6d4f1c",
  "status": "queued",
  "submitted_at": "2026-05-12T10:00:00Z",
  "started_at": null,
  "completed_at": null,
  "processing_seconds": null,
  "error": null,
  "run_folder": null,
  "result_path": null,
  "summary": null
}
```

**Errors**

- `400 Bad Request` — `file_path` doesn't exist, or `start_from=region` but
  the path isn't a directory.
- `422 Unprocessable Entity` — schema violation (e.g. unknown `start_from`).

---

### `GET /jobs/{job_id}`  →  `200 OK`

Lightweight status poll. Same body shape as the `POST /jobs` response, filled
in as the job progresses.

**Status lifecycle**

```
queued → running → done
              └──→ failed
```

**Example — running**

```json
{
  "job_id": "9c7b2f3a8e6d4f1c",
  "status": "running",
  "submitted_at": "2026-05-12T10:00:00Z",
  "started_at": "2026-05-12T10:00:01Z"
}
```

**Example — done**

```json
{
  "job_id": "9c7b2f3a8e6d4f1c",
  "status": "done",
  "submitted_at": "2026-05-12T10:00:00Z",
  "started_at":   "2026-05-12T10:00:01Z",
  "completed_at": "2026-05-12T10:04:33Z",
  "processing_seconds": 272.1,
  "error": null,
  "run_folder": "/shared/storage/scans/run_2026-05-12_10-00-01",
  "result_path": "/shared/storage/scans/result/office_floor3_rooms.json",
  "summary": {
    "n_storeys": 1,
    "total_rooms": 6,
    "total_area_m2": 142.3
  }
}
```

**Errors**

- `404 Not Found` — unknown `job_id`.

---

### `GET /jobs/{job_id}/results`  →  `200 OK`

Returns the full merged `_rooms.json` payload (under `data`) plus the same
status fields. Used by the platform to render rooms/areas once processing
finishes.

**Response (done)**

```json
{
  "job_id": "...",
  "status": "done",
  "submitted_at": "...",
  "completed_at": "...",
  "processing_seconds": 272.1,
  "result_path": "...",
  "run_folder": "...",
  "summary": {"n_storeys": 1, "total_rooms": 6, "total_area_m2": 142.3},
  "data": {
    "schema_version": "1.0",
    "scan_name": "office_floor3",
    "run_timestamp": "2026-05-12_10-00-01",
    "n_storeys": 1,
    "total_rooms": 6,
    "total_area_m2": 142.3,
    "storeys": [
      {
        "storey_index": 1,
        "height_range": [0.0, 2.7],
        "n_rooms": 6,
        "area_m2": 142.3,
        "rooms": [
          {"room_id": 0, "area_m2": 24.1, "height_min": 0.0, "height_max": 2.7, "...": "..."}
        ]
      }
    ]
  }
}
```

The `data` field exactly mirrors the file written by
`pipeline_paths.merge_rooms_json`. The schema is stable across single- and
multi-storey scans — single-storey is just `n_storeys=1` with one element in
the `storeys` array.

**Response (failed)**

`200 OK` with `status="failed"`, `data=null`, and `error` populated. The
service intentionally does **not** return 5xx on pipeline failure — the HTTP
call succeeded, the *job* failed. Distinguishing is the platform's job.

```json
{
  "job_id": "...",
  "status": "failed",
  "error": "run_pipeline.py exited with code 1. See /srv/.../9c7b2f3a8e6d4f1c.log.",
  "data": null
}
```

**Errors**

- `404 Not Found` — unknown `job_id`.
- `409 Conflict` — job is still `queued` or `running` (poll `/jobs/{id}` first).

---

### `DELETE /jobs/{job_id}`  →  `204 No Content`

Remove a finished job from the in-memory store. Does **not** delete pipeline
output files on disk — those are the platform's to retain or clean up.

**Errors**

- `404 Not Found` — unknown `job_id`.
- `409 Conflict` — job is still running.

---

## Polling cadence

A typical mid-size scan (~30M points, single storey) takes 3–10 minutes.
Recommended polling:

- First poll: **5 seconds** after submission (catches early failures).
- Subsequent: every **15–30 seconds** until `status` is `done` or `failed`.

There is no push/webhook channel today. If the platform needs one, add it as a
separate ticket — it's a 30-line addition (POST to `callback_url` on
completion).

---

## File path conventions

The service does **not** stream uploads. It expects `file_path` to be readable
on its own filesystem. Two common deployment patterns:

1. **Shared volume** — the platform writes the scan to a shared mount; the
   service reads from there. Simplest.
2. **Object storage + sidecar** — the platform stores in S3/blob storage and
   downloads to a local path before calling the service. The platform supplies
   the local path.

Either way, the service's responsibility starts and ends at `file_path`.

---

## Output locations

After a successful run, the service writes / overwrites:

```
<dirname(file_path)>/
├── run_<timestamp>/                    full pipeline run (logs, intermediates)
└── result/                             user-facing artifacts
    ├── <base>_rooms.json               ← the JSON returned in `data`
    ├── <base>_room_map.png             (single storey)
    ├── <base>_storey_N_room_map.png    (multi-storey)
    └── .run_timestamp                  marker pointing at the run folder
```

`<base>` is the input filename stem with `_preprocessed` stripped if present.

The platform may safely read `result/` directly (e.g. for the PNG room maps)
once `status` is `done`. The `run_<timestamp>/` folder is for debugging — the
platform should treat it as opaque.

**Concurrency caveat:** the service does not lock `result/`. Two concurrent
jobs against the same scan root will race and the later one wins. The platform
should serialize jobs per scan root.

---

## Service-side logs

Per-job subprocess output is captured at:

```
<pipeline_root>/.service_logs/<job_id>.log
<pipeline_root>/.service_logs/<job_id>_params.json     (if options were passed)
```

These exist solely for our debugging — the platform never reads them.

---

## Smoke test (local)

You can validate the full contract on a developer laptop without backend
access:

```bash
# Terminal 1
uvicorn pipeline_service:app --port 8000 --reload

# Terminal 2 — submit a real scan
curl -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "file_path": "/mnt/c/Users/dober/Desktop/scans/test_office.ply",
    "start_from": "preprocess",
    "options": {"region_growing_mode": "bottleneck_off"}
  }'
# → {"job_id": "abc123", "status": "queued", ...}

curl http://localhost:8000/jobs/abc123
# → {"status": "running", ...}  (poll every 30s)

curl http://localhost:8000/jobs/abc123/results
# → 200 with full data payload, or 409 if still running.
```

Automated contract tests (subprocess stubbed):

```bash
pytest tests/test_pipeline_service.py -v
```

---

## What this service does NOT do

- **No auth.** Add a reverse proxy + API key if exposed beyond a private VPC.
- **No persistence.** Restarting the service forgets every job. The merged
  JSON on disk persists — but `job_id`s do not.
- **No queueing.** Submitting 50 jobs at once kicks off 50 subprocesses
  immediately. The platform should rate-limit, or we add a `concurrent_jobs`
  cap (one line of code).
- **No cancel endpoint.** A submitted job runs to completion. If needed, add
  one and propagate `proc.terminate()` to the subprocess.
- **No webhooks.** Polling only.

Each of these is intentionally deferred until there's a concrete platform
requirement. None block the initial integration.
