# Pipeline Service — Integration Contract

`pipeline_service.py` is a thin HTTP wrapper around `run_pipeline.py` that lets
the platform's processing service trigger end-to-end scan processing without
talking to the interactive CLI.

This document is the **contract** the backend integrates against. The pipeline
team (us) owns the contract; the backend team (colleagues) owns the calls.

---

## TL;DR

The service supports **two integration modes** in the same process:

```
┌───────────────────────────────── Blob mode (production) ────────────────────────────────┐
│                                                                                         │
│  amp2-backend  ──POST /hooks/new-segmentation-job──►  pipeline-service                  │
│  amp2-backend  ◄──POST /segmentation-service/hooks/on-end──  pipeline-service           │
│                                                                                         │
│  Both ends read/write a shared Azure Blob Storage account.                              │
│  Auth: Bearer APP_API_KEY  +  IP whitelist.                                             │
└─────────────────────────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────── Local mode (dev / smoke test) ─────────────────────────┐
│                                                                                         │
│  caller  ──POST /jobs──►  pipeline-service                                              │
│  caller  ──GET  /jobs/{id}/results──►                                                   │
│                                                                                         │
│  No auth, no Azure. ``file_path`` is an absolute path on the service host.              │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

The shape **the platform integrates against in production is blob mode**. Local
mode exists so developers can smoke-test the pipeline without Azure
infrastructure — see the SERVICE.md smoke test at the bottom of this file.

---

## Run

```bash
pip install -r requirements.txt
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

### Environment variables

| Var | Required | Used by | Purpose |
|---|---|---|---|
| `APP_API_KEY` | Blob mode | inbound auth + outbound callback | Shared secret with `amp2-backend`. **Fails closed**: if unset, all `/hooks/*`, `/health`, `/queue/info` return 503. |
| `APP_WHITELISTED_IPS` | Optional | inbound auth | Comma-separated list of allowed caller IPs. If unset, no IP filtering is applied. |
| `MAIN_BACKEND_ENDPOINT` | Blob mode | on-end callback | Base URL of `amp2-backend` (e.g. `https://backend.example.com`). If unset, callbacks are silently skipped. |
| `AZURE_STORAGE_CONNECTION_STRING` | Blob mode | download / upload / delete | Connection string for the shared Azure Storage account (works with Azurite locally). |
| `PIPELINE_MAX_CONCURRENT_JOBS` | Optional | job scheduling | Max pipeline subprocesses run at once. Excess jobs wait (local-mode jobs stay `queued`). Each job uses **all CPU cores**, so raise this only on hosts with spare capacity. Defaults to `1` (fully serialized). Invalid / `<1` values clamp to `1`. Surfaced in `GET /health` as `max_concurrent_jobs`. |
| `JOB_RETENTION_SECONDS` | Optional | job store | How long a **finished** (`done`/`failed`) job record is kept in memory after completion before the background reaper evicts it. Defaults to `3600` (1 h). Surfaced in `GET /health` as `job_retention_seconds`. |
| `MAX_FINISHED_JOBS` | Optional | job store | Hard cap on retained finished job records; when exceeded the reaper evicts the oldest finished jobs first (independent of the TTL). Defaults to `1000`. Surfaced in `GET /health` as `max_finished_jobs`. |

Local mode requires none of these (the scheduling / retention vars still apply if set).

See `.env.example` at the repo root.

---

## Auth (blob mode only)

Protected routes (`/hooks/*`, `/health`, `/queue/info`) require **both**:

1. **API key.** `Authorization: Bearer ${APP_API_KEY}` — same shared secret on
   inbound calls and on the outbound on-end callback (mirrors the Potree
   service convention).
2. **IP whitelist.** If `APP_WHITELISTED_IPS` is set, the caller's IP must
   match. If unset, IP filtering is skipped.

| Status | Reason |
|---|---|
| `403 Forbidden` | Missing / wrong API key, or caller IP not in whitelist |
| `503 Service Unavailable` | `APP_API_KEY` is not configured on the server (fails closed) |

`GET /` is the only public probe — it returns the service name and version
and is the right target for unauthenticated liveness checks.

---

## Endpoints

### `GET /`  →  `200 OK`

Public probe. No auth. Returns service identity.

```json
{ "name": "3D Geodata Pipeline Service", "version": "0.2.0" }
```

---

### `GET /health`  →  `200 OK`   *(auth)*

Includes Azure connectivity and callback configuration status.

```json
{
  "status": "ok",
  "pipeline_root": "/srv/3D-Geodata-Pipeline",
  "jobs_total": 3,
  "jobs_running": 1,
  "info": {
    "storage": { "status": "up" },
    "callback": { "configured": true }
  }
}
```

`info.storage.status` is `"down"` (with a `reason` field) if the Azure account
cannot be reached or the connection string is missing.

---

### `GET /queue/info`  →  `200 OK`   *(auth)*

Job counts by state — same shape as the Potree service.

```json
{ "active": 2, "completed": 150, "failed": 3 }
```

---

## Blob mode

### `POST /hooks/new-segmentation-job`  →  `200 OK`   *(auth)*

Queue a new segmentation job. The pipeline downloads the source from Azure,
runs all four stages, uploads `<base>_rooms.json` back to the same prefix,
deletes the source blob, and POSTs a callback to your backend.

**Headers**

```
Content-Type: application/json
Authorization: Bearer ${APP_API_KEY}
```

**Request body**

| Field | Type | Required | Notes |
|---|---|---|---|
| `type` | `"las"` \| `"laz"` \| `"lcc"` | yes | Input file format. |
| `container` | string | yes | Azure container name. |
| `prefix` | string | yes (may be `""`) | Folder path inside the container. |
| `file` | string | yes | Blob file name (with extension). |
| `options` | object | no | Per-job pipeline overrides — see "Options" below. |
| *(any other field)* | any | no | Preserved verbatim and round-tripped in the callback's `data` payload. Use for project IDs, user IDs, etc. |

**Example**

```json
{
  "type": "las",
  "container": "client-abc",
  "prefix": "scans/building-1",
  "file": "floor3.las",
  "projectId": "proj-99",
  "uploadedBy": "user-7",
  "options": {
    "region_growing_mode": "bottleneck_off"
  }
}
```

**Response**

```
200 OK
"New segmentation job was added to the queue"
```

The job_id is **not** returned in the response body — the platform correlates
results via the passthrough fields (e.g., `projectId`) echoed back in the
callback. Match the Potree convention.

**Errors**

| Status | Meaning |
|---|---|
| `200 OK` | Job queued. |
| `403 Forbidden` | API key invalid or caller IP not whitelisted. |
| `422 Unprocessable Entity` | Validation error (missing fields, unknown `type`). |
| `503 Service Unavailable` | `APP_API_KEY` unset, or Azure storage unreachable at submission time. |

---

### Options

`options` is shared by blob and local mode. Any field omitted (or `null`)
falls back to the pipeline's bracket / auto default.

| Field | Type | Default | Notes |
|---|---|---|---|
| `region_growing_mode` | `"bottleneck_off"` \| `"bottleneck_on"` \| `"watershed"` | `"bottleneck_off"` | Room-splitter mode. |
| `voxel_size` | float \| null | strategy default | Voxel size in metres. |
| `std_multiplier` | float \| null | strategy default | SOR std multiplier. **Do not set below 1.7** — strips ceiling points. |
| `consistency_threshold` | float \| null | strategy default | Normal consistency threshold (0–1). |

---

### What the pipeline does (blob mode flow)

1. **Download.** `{container}/{prefix}/{file}` →
   `./temp/storage/{container}/{job_id}/{file}` (streaming).
2. **Run.** `python run_pipeline.py --input <tempfile> --start-from preprocess`
   under a per-job tempdir. All four stages run end-to-end.
3. **Upload result.** The merged result is uploaded to
   `{container}/{prefix}/<base>_rooms.json` where `<base>` is the input
   filename stem (e.g., `floor3.las` → `floor3_rooms.json`).
4. **Upload room maps.** Any room-map PNG produced under `result/` is
   uploaded alongside the JSON: `<base>_room_map.png` (single-storey) and
   `<base>_storey_N_room_map.png` (multi-storey, one per floor). This step
   is best-effort — failures are recorded in the job's ``warning`` field
   but do **not** fail the job.
5. **Delete source.** `{container}/{prefix}/{file}` is deleted after a
   successful upload — matches the Potree service's behavior. If you need
   to retain the original, copy it before submitting.
6. **Cleanup.** The per-job tempdir is removed.
7. **Callback.** A POST is sent to
   `${MAIN_BACKEND_ENDPOINT}/segmentation-service/hooks/on-end`.

If the rooms.json upload fails, steps 4–6 are short-circuited (the source
blob stays in Azure so the job can be retried) and a failure callback is
sent. PNG upload failures (step 4) do not roll back the JSON upload.

---

### On-end callback (what the backend receives)

```
POST ${MAIN_BACKEND_ENDPOINT}/segmentation-service/hooks/on-end
Authorization: Bearer ${APP_API_KEY}
Content-Type: application/json
```

**Payload**

```json
{
  "data": {
    "type": "las",
    "container": "client-abc",
    "prefix": "scans/building-1",
    "file": "floor3.las",
    "projectId": "proj-99",
    "uploadedBy": "user-7",
    "options": { "region_growing_mode": "bottleneck_off", "voxel_size": null,
                 "std_multiplier": null, "consistency_threshold": null }
  },
  "info": {
    "jobId":        "9c7b2f3a8e6d4f1c",
    "status":       "completed",
    "failedReason": null,
    "addedOn":      1707750000000,
    "startedOn":    1707750001000,
    "finishedOn":   1707750045000
  }
}
```

| `info` field | Type | Notes |
|---|---|---|
| `jobId` | string | Internal job UUID. |
| `status` | `"completed"` \| `"failed"` | |
| `failedReason` | string \| null | Populated on failure. |
| `addedOn` | int (ms) | Job submission time. |
| `startedOn` | int (ms) | When download began (start of work). |
| `finishedOn` | int (ms) | When the job entered its terminal state. |

`data` is the **original submission**, including any passthrough fields you
added. `options` reflects the merged set of values the pipeline actually ran
with (defaults filled in for fields you didn't send).

**Retry behavior.** If your backend is temporarily unavailable, the pipeline
retries the callback up to **5 times** with exponential backoff. Retries fire
on network errors and HTTP 5xx responses. 4xx is **not** retried (it almost
always means a contract bug — fix and resubmit).

If all retries are exhausted, the callback is dropped but the result is
**already in Azure** at `{container}/{prefix}/<base>_rooms.json`. The backend
can recover by reading from blob storage directly.

**No callback configured.** If `MAIN_BACKEND_ENDPOINT` is unset on the
pipeline service, callbacks are silently skipped. Useful for standalone
testing.

---

## Local mode (dev / smoke testing)

The original local-path API is preserved for development. **No auth**,
**no Azure**, `file_path` is read directly from the service's filesystem.

### `POST /jobs`  →  `202 Accepted`

```json
{
  "file_path": "/shared/storage/scans/office_floor3.ply",
  "start_from": "preprocess",
  "options": {
    "region_growing_mode": "bottleneck_off",
    "voxel_size": null,
    "std_multiplier": null,
    "consistency_threshold": null
  }
}
```

| Field        | Type     | Required | Notes |
|--------------|----------|----------|-------|
| `file_path`  | string   | yes      | **Absolute path on the service's filesystem.** Must already exist. |
| `start_from` | enum     | yes      | `preprocess` \| `ransac` \| `region` |
| `options`    | object   | no       | Same shape as blob mode (above). |

**`start_from` shapes:**

| Value         | `file_path` must be                                   |
|---------------|--------------------------------------------------------|
| `preprocess`  | A raw scan (`.ply`, `.las`, `.laz`, `.lcc`)            |
| `ransac`      | A `*_preprocessed.ply`                                 |
| `region`      | An existing **run folder** (timestamped directory)     |

**Response (202)** — same body shape as `GET /jobs/{id}` below, with
`status: "queued"` and `mode: "local"`.

**Errors**

- `400 Bad Request` — `file_path` doesn't exist, or `start_from=region` but
  the path isn't a directory.
- `422 Unprocessable Entity` — schema violation (e.g. unknown `start_from`).

---

### `GET /jobs/{job_id}`  →  `200 OK`

Status poll. Works for both blob-mode and local-mode jobs.

**Status lifecycle**

```
queued → running → done
              └──→ failed
```

**Example — blob mode, done**

```json
{
  "job_id": "9c7b2f3a8e6d4f1c",
  "mode": "blob",
  "status": "done",
  "submitted_at": "2026-05-19T10:00:00Z",
  "started_at":   "2026-05-19T10:00:01Z",
  "completed_at": "2026-05-19T10:04:33Z",
  "processing_seconds": 272.1,
  "error": null,
  "run_folder": "/srv/.../temp/storage/client-abc/9c7b.../run_2026-05-19_10-00-01",
  "result_path": "/srv/.../temp/storage/client-abc/9c7b.../result/floor3_rooms.json",
  "uploaded_blob": "client-abc/scans/building-1/floor3_rooms.json",
  "summary": { "n_storeys": 1, "total_rooms": 6, "total_area_m2": 142.3 }
}
```

For blob jobs, `run_folder` and `result_path` point inside the per-job
tempdir and are **removed after upload**. They're only useful while the job
is running. The authoritative result is `uploaded_blob`.

For local jobs, `run_folder` and `result_path` are persistent paths on the
service host (the user keeps them).

**Errors**

- `404 Not Found` — unknown `job_id`.

---

### `GET /jobs/{job_id}/results`  →  `200 OK`

Returns the full merged `_rooms.json` payload under `data`, plus the same
status fields. Used by callers (local mode mostly) to fetch the rooms data
without going to Azure.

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
    "run_timestamp": "2026-05-19_10-00-01",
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
output files on disk or in Azure — those are the platform's to retain or
clean up.

**Errors**

- `404 Not Found` — unknown `job_id`.
- `409 Conflict` — job is still running.

---

## Polling cadence

A typical mid-size scan (~30M points, single storey) takes 3–10 minutes.

**Blob mode**: the platform should **not poll** in normal operation — wait
for the on-end callback. `GET /jobs/{id}` is available for debugging and as
a fallback when a callback is suspected lost.

**Local mode**: poll `GET /jobs/{id}`.
- First poll: **5 seconds** after submission (catches early failures).
- Subsequent: every **15–30 seconds** until `status` is `done` or `failed`.

---

## File path & blob conventions

### Blob mode (Azure)

| Path | Direction | When |
|---|---|---|
| `{container}/{prefix}/{file}` | backend → service | source scan, uploaded by backend before submission |
| `{container}/{prefix}/<base>_rooms.json` | service → backend | merged result, uploaded after success |
| `{container}/{prefix}/<base>_room_map.png` | service → backend | single-storey room map, uploaded after success (best-effort) |
| `{container}/{prefix}/<base>_storey_N_room_map.png` | service → backend | multi-storey room maps, one per floor (best-effort) |

`<base>` is the source filename **stem** (extension stripped). For
`floor3.las` the result JSON is `floor3_rooms.json` and the room map is
`floor3_room_map.png`. Room-map PNGs are typically 100 KB – 2 MB each.

The source blob is **deleted** after successful upload of the JSON. Keep
a copy in your backend if you need to retain the original.

### Local mode

The service does **not** stream uploads. `file_path` must be readable on the
service's own filesystem (shared mount, sidecar download, or a developer
laptop running both ends).

---

## On-disk run layout

Both modes write the same internal layout, just in different roots:

| Mode | Root |
|---|---|
| Local | `dirname(file_path)/` |
| Blob | `./temp/storage/{container}/{job_id}/` *(deleted after callback)* |

```
<root>/
├── run_<timestamp>/                    full pipeline run (logs, intermediates)
└── result/                             user-facing artifacts
    ├── <base>_rooms.json               ← the JSON returned in `data` / uploaded to Azure
    ├── <base>_room_map.png             single-storey room map (uploaded to Azure in blob mode)
    ├── <base>_storey_N_room_map.png    multi-storey room maps, one per floor (uploaded to Azure)
    └── .run_timestamp                  marker pointing at the run folder
```

Both the JSON and any `_room_map.png` files are uploaded to Azure under the
same `{container}/{prefix}/` in blob mode. The JSON upload is contract-
critical (failure → job fails). PNG uploads are best-effort: failures are
recorded under the job's ``warning`` field but do not fail the job.

**Concurrency caveat (blob mode):** the service does not lock the destination
blob. Two concurrent jobs targeting the same `{container, prefix}` will race
on `<base>_rooms.json` — the later upload wins. The platform should
serialize jobs per `{container, prefix}` pair if that matters.

---

## Service-side logs

Per-job subprocess output is captured at:

```
<pipeline_root>/.service_logs/<job_id>.log
<pipeline_root>/.service_logs/<job_id>_params.json     (if options were passed)
```

These exist solely for our debugging — the platform never reads them.

---

## Smoke test (local mode, no Azure)

You can validate the pipeline end-to-end on a developer laptop without
backend or Azure access:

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

## Smoke test (blob mode, against Azurite)

```bash
# 1. Run Azurite (from amp2-backend's docker-compose, or standalone)
docker run -p 10000:10000 mcr.microsoft.com/azure-storage/azurite \
  azurite-blob --blobHost 0.0.0.0

# 2. Configure the pipeline service
export APP_API_KEY=dev-secret
export AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEEcsxR5RTnUuLY/...;BlobEndpoint=http://localhost:10000/devstoreaccount1;"
# MAIN_BACKEND_ENDPOINT left unset → callbacks skipped

# 3. Start the service
uvicorn pipeline_service:app --port 8000

# 4. Upload a scan to Azurite, then submit:
curl -X POST http://localhost:8000/hooks/new-segmentation-job \
  -H "Authorization: Bearer dev-secret" \
  -H "Content-Type: application/json" \
  -d '{"type":"las","container":"client-abc","prefix":"scans/test",
       "file":"floor3.las","projectId":"smoke-1"}'
# → 200 "New segmentation job was added to the queue"

# 5. Check Azurite for client-abc/scans/test/floor3_rooms.json
```

---

## What this service does NOT do

- **No auth on local-mode `/jobs*` routes.** Intentional — dev convenience.
  Put a reverse proxy in front if exposed beyond a private network.
- **No persistence (single-replica only).** Job state lives in an in-memory
  dict, so restarting the service forgets every job. Results on disk (local
  mode) and in Azure (blob mode) persist; `job_id`s do not. **A restart while
  a blob job is in flight loses it silently — the on-end callback never
  fires.** Memory growth itself is bounded (a background reaper evicts finished
  jobs per `JOB_RETENTION_SECONDS` / `MAX_FINISHED_JOBS`), but surviving a
  restart needs a durable store (Redis) — swap the `_JOBS` dict when the
  platform needs multi-replica or restart-safe jobs.
- **Concurrency is capped, not a full queue.** `PIPELINE_MAX_CONCURRENT_JOBS`
  (default 1) bounds how many pipeline subprocesses run at once; excess
  submissions wait on an in-process semaphore rather than all spawning at
  once. There is no durable/priority queue — for that, see the persistence
  note above.
- **No cancel endpoint.** A submitted job runs to completion. If needed,
  propagate `proc.terminate()` to the subprocess.
- **No intermediate-stage artifacts in Azure.** The per-stage PLYs
  (`*_floor.ply`, `*_walls.ply`, etc.) and stage logs live only in the
  per-job tempdir and are deleted after the run. If the backend ever wants
  these (e.g., to power a 3D viewer), it's a one-line addition next to the
  PNG upload step.

Each of these is intentionally deferred until there's a concrete platform
requirement. None block the initial integration.
