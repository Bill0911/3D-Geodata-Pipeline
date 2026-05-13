---
name: processing-service
description: HTTP service layer for headless pipeline triggering — pipeline_service.py + run_pipeline.py headless flags. Load when adding endpoints, changing the job lifecycle, modifying how options are passed to the pipeline, debugging why a job stays queued/running, or updating the API contract with the backend team.
---

# Processing Service

## Load this skill when

- Adding or changing endpoints in `pipeline_service.py`
- Modifying how `--input` / `--start-from` flags work in `run_pipeline.py`
- Debugging a job stuck in `queued` or `running` state
- Changing what gets passed to the pipeline subprocess (options, params JSON)
- Updating result discovery logic (the `.run_timestamp` marker read)
- The backend team asks "what do I call and what do I get back"
- Adding auth, webhooks, a cancel endpoint, or a concurrency cap
- Understanding why `run_folder` is `null` in a response

Do **not** load this skill for questions about the pipeline stages themselves
(preprocessing, RANSAC, clustering, region growing) — those have their own skills.
This skill covers only the HTTP integration layer.

---

## Architecture at a Glance

```
Backend Processing Service (colleagues' code)
          │
          │  POST /jobs  {"file_path": "...", "start_from": "preprocess", "options": {...}}
          ▼
   pipeline_service.py              ← FastAPI app, owns job state
          │
          │  asyncio.create_subprocess_exec(
          │      python run_pipeline.py
          │          --input <file_path>
          │          --start-from <start_from>
          │          [--params <job_id>_params.json]
          │  )
          ▼
   run_pipeline.py (headless mode)  ← skips file picker + entry prompt
          │
          │  runs 4 pipeline stages non-interactively
          │
          ▼
   <scan_root>/result/<base>_rooms.json   ← written by _publish_results()
   <scan_root>/result/.run_timestamp      ← run folder marker
          │
          ▼
   pipeline_service.py reads both files, updates _JOBS[job_id], responds
          │
          ▼
   GET /jobs/{id}/results → full merged rooms.json in response body
```

The service does **not** import pipeline code at job time — it spawns a fresh
Python subprocess. This means pipeline crashes cannot kill the API server.

---

## Headless Mode in `run_pipeline.py`

Two new CLI flags were added to `run_pipeline.py`:

| Flag | Type | Purpose |
|------|------|---------|
| `--input PATH` | string | Absolute path to scan / preprocessed PLY / run folder |
| `--start-from STAGE` | enum | `preprocess` \| `ransac` \| `region` — skips the interactive entry prompt |

Both flags must be provided together (XOR check in `main()`). Neither flag
appears in tune mode — `--tune` + `--input` is rejected with exit code 2.

`--params FILE` is still honoured alongside the headless flags for deterministic
replay of previously tuned values.

### What each `start_from` value expects

| `start_from` | `--input` must be | Pipeline enters at |
|---|---|---|
| `preprocess` | raw scan (`.ply`, `.las`, `.laz`, `.lcc`) | `stage_preprocessing` |
| `ransac` | `*_preprocessed.ply` | `stage_ransac` |
| `region` | existing timestamped run folder (directory) | `stage_region_growing` |

Validation lives in `_validate_headless_input()` (`run_pipeline.py`). It checks
path existence and — for `ransac` — that the extension is `.ply`. If validation
fails, exit code is **2** (argparse convention for usage errors), distinct from
a pipeline failure (exit code **1**). The service maps code 2 → `"failed"` with
a descriptive error string.

### What headless mode bypasses

- The file-picker dialogs (`pick_input_file`, `pick_preprocessed_file`,
  `pick_run_folder` in `preprocessing/cli.py`)
- The `prompt_choice("Where would you like to start?", ...)` at the top of
  `main()`

Everything else is unchanged — all four quality gates still auto-proceed because
AUTO mode (`interactive=False`) was already implemented before this feature.

---

## Job Lifecycle

```
queued → running → done
              └──→ failed
```

All state lives in `_JOBS: dict[str, dict]` + `_JOBS_LOCK: asyncio.Lock`.
The lock is held only for the dict update, never across I/O. Background tasks
call `asyncio.create_task(_run_job(job_id, req))` and update the record at
three moments:

1. **Before subprocess** — flip to `running`, record `started_at`
2. **After subprocess exits non-zero** — flip to `failed`, record `error`
3. **After result file read** — flip to `done`, store full JSON, compute summary

The only way a job stays `running` indefinitely is if the subprocess hangs.
There is no timeout today — add one by wrapping the `await proc.wait()` in
`asyncio.wait_for(..., timeout=seconds)` if the platform needs a hard cap.

---

## Options → Params File

When the platform passes non-null options, `_write_params_file()` writes a
temporary `_pipeline_params.json` to `.service_logs/<job_id>_params.json` and
passes it to the subprocess via `--params`. The pipeline reads it in PARAMS
mode, which re-uses the same code path as a saved tune-run.

Supported keys (mirrors `_PARAM_KEYS` in `run_pipeline.py`):

| Key | Type | Pipeline default when null |
|-----|------|---------------------------|
| `region_growing_mode` | `bottleneck_off` \| `bottleneck_on` \| `watershed` | `bottleneck_off` (service default) |
| `voxel_size` | float (metres) | bracket auto-pick from point count |
| `mad_multiplier` | float | `3.0` |
| `planarity_quantile` | float | `0.10` |
| `kdtree_workers` | int | `-1` (all cores) |
| `max_voxel_points` | int | `4_000_000` |

`region_growing_mode` always has a value (defaults to `bottleneck_off` in
`ProcessingOptions`), so `--params` is **always** passed even if the platform
sends no explicit overrides. This overrides the AUTO mode default of
`"watershed"`. If you want the pipeline to run its own default, either remove
`region_growing_mode` from `ProcessingOptions` or make it truly optional
(`None` → don't include in params file).

---

## Result Discovery

After the subprocess completes successfully, the service computes the expected
JSON path using `RunPaths.for_new_run(file_path)` (for `preprocess` / `ransac`)
or `RunPaths.from_run_folder(file_path)` (for `region`). This mirrors exactly
what `run_pipeline.py` does internally.

The run folder is resolved via `_resolve_run_folder()`:

1. Read `<scan_root>/result/.run_timestamp`
2. Try `<scan_root>/run_<timestamp>/` (new layout)
3. Try `<scan_root>/<base>/Run_<timestamp>/` (legacy layout)
4. Return `None` if neither exists

`run_folder` in the response is **advisory** (for human debugging). `result_path`
is the authoritative location of the merged JSON. The platform should use
`data` from the API response, not try to read `result_path` directly.

---

## Subprocess Log Files

Per-job subprocess stdout + stderr is captured to:

```
<pipeline_root>/.service_logs/<job_id>.log
```

The log starts with two comment lines:
```
# command: python run_pipeline.py --input ... --start-from ...
# expected result: .../result/<base>_rooms.json
```

followed by all pipeline output. When a job fails, the `error` field in the
response includes the log path so a developer can tail it without querying the
service.

`.service_logs/` is `.gitignore`-able — it contains no source code, only
runtime output.

---

## API Contract Reference

### Endpoints

| Method | Path | Status | Purpose |
|--------|------|--------|---------|
| `GET` | `/health` | 200 | Liveness probe |
| `POST` | `/jobs` | 202 | Submit scan, returns `job_id` immediately |
| `GET` | `/jobs/{id}` | 200 | Status + summary (no geometry) |
| `GET` | `/jobs/{id}/results` | 200 / 409 | Full `_rooms.json` payload when done |
| `DELETE` | `/jobs/{id}` | 204 | Remove finished job from memory |

### Status codes that require special handling

| Code | When | Meaning |
|------|------|---------|
| `202` | POST /jobs success | Job accepted and queued |
| `400` | POST /jobs | `file_path` doesn't exist on the server |
| `404` | any `/jobs/{id}` | Unknown `job_id` (or restarted service) |
| `409` | GET /results (job not done) | Poll `/jobs/{id}` first |
| `409` | DELETE (job running) | Wait for completion |

### Failed jobs on `/results`

A **failed** job returns `200 OK` (not 5xx) with `status="failed"`, `data=null`,
and `error` filled. The platform distinguishes success vs failure via `status`,
not the HTTP code. This is intentional — the HTTP call succeeded, the pipeline
job failed.

---

## Concurrency and Statefulness

**Workers = 1.** Job state (`_JOBS` dict) lives in the process. With multiple
uvicorn workers, each worker owns an independent dict and `job_id`s from one
worker are invisible to another.

If the platform needs multiple workers:
1. Replace `_JOBS` + `_JOBS_LOCK` with a Redis client
2. Serialise job records to JSON before storing (remove `_result_data` key or
   store it as a Redis hash field)
3. Use `uvicorn --workers N` freely after that

**Concurrent runs to the same scan root overwrite `result/`.** The platform
should serialize calls per `file_path` root if result integrity matters.

---

## Adding a Capability — Decision Map

| What to add | Where |
|---|---|
| New pipeline option (e.g. `force_single_storey`) | Add to `ProcessingOptions`, add key to `_PARAM_KEYS`, add to `_write_params_file` output |
| New `--start-from` entry point | Add to `run_pipeline.py` `_parse_args` choices + `main()`, add to `_validate_headless_input`, add to `StartFrom` literal in service |
| Auth (API key) | FastAPI dependency on all endpoints; add `api_key: str = Header(...)` |
| Webhook on completion | In `_run_job`, after flipping to `done`, POST `callback_url` from the job request |
| Concurrency cap | `asyncio.Semaphore(N)` acquired before subprocess spawn in `_run_job` |
| Cancel endpoint | Store `proc` in `_JOBS[job_id]["_proc"]`, add `POST /jobs/{id}/cancel` that calls `proc.terminate()` |
| Job TTL / cleanup | Background `asyncio.create_task` that sleeps and `del _JOBS[job_id]` |
| Redis persistence | Swap `_JOBS` dict for a `redis.asyncio.Redis` client; one async read/write per lock section |

---

## Diagnostics

### `UnicodeEncodeError: 'charmap' codec can't encode character '\uXXXX'`

Symptom: pipeline crashes immediately with exit code 1; log tail shows the
exception inside `rich/_win32_console.py` → `cp1252.py`.

Root cause: on Windows, subprocess stdout pipes default to **cp1252**.
`pipeline_ui.reporter` uses `rich`, which emits Unicode bullets and box-drawing
characters (`●` U+25CF, `─` U+2500, etc.). Cp1252 can't encode them, and rich's
legacy-Windows renderer writes through the pipe's text encoding rather than
the Win32 `WriteConsoleW` API used in real terminals.

Fix (already applied in `_run_job`): the service spawns subprocesses with
`PYTHONIOENCODING=utf-8` + `PYTHONUTF8=1` in the env, and opens the log file
in **binary mode** so subprocess bytes flow through unchanged. If you ever
refactor the subprocess invocation, preserve both — running the pipeline
interactively masks this bug because real consoles bypass the text encoding
layer entirely.

### Job stays `queued` forever

`asyncio.create_task` was called but the event loop is blocked. Check if any
synchronous code in `pipeline_service.py` is blocking the loop. The subprocess
itself runs outside the loop — this should not happen in normal operation.

### Job stays `running` forever

The subprocess hung. Identify it with:
```bash
ps aux | grep run_pipeline.py
```
Kill it and the job will stay `running` in memory until the service restarts.
Add `asyncio.wait_for` around `proc.wait()` to bound execution time.

### `"no result at ..."` error after exit code 0

The pipeline ran but `_publish_results()` didn't fire. This happens when:
- The pipeline aborted at `stage_clustering` (`return None` path) even in auto
  mode — check `.service_logs/<job_id>.log` for `"Pipeline stopped"`
- `run_folder` was `None` because `_publish_results` requires a `RunPaths`
  instance (`paths is not None` check in `run_pipeline.py` line ~837)
- `--start-from region` was used and the picked folder already had clustering
  outputs but region-growing failed silently

### `run_folder` is `null` in the response

`.run_timestamp` marker wasn't written — `_publish_results()` didn't complete.
See "no result at" diagnostic above.

### Exit code 2 from subprocess

Validation failure in `_validate_headless_input`. Most common causes:
- `file_path` was relative, not absolute
- `start_from="region"` but a file was passed instead of a directory
- `start_from="ransac"` but a `.las` file (not `.ply`) was passed

---

## Files Owned by This Skill

| File | Role |
|------|------|
| `pipeline_service.py` | FastAPI app — all endpoints and job state |
| `run_pipeline.py` | `_validate_headless_input`, `--input`/`--start-from` flags in `_parse_args` and `main()` |
| `requirements-service.txt` | Optional deps (`fastapi`, `uvicorn`, `pydantic`, `httpx`) |
| `tests/test_pipeline_service.py` | Contract tests with stubbed subprocess |
| `SERVICE.md` | Human-readable integration contract for the backend team |
| `.service_logs/` | Runtime per-job logs (not in source control) |

See **SERVICE.md** for the full API contract document the backend team integrates against.
See `pipeline-orchestration` SKILL for everything about `run_pipeline.py` outside
of the headless flags.
