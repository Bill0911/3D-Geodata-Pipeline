"""
test_service_trigger.py — end-to-end trigger test for pipeline_service.py.

Usage
-----
    # Terminal 1: start the service (only once)
    uvicorn pipeline_service:app --port 8000

    # Terminal 2: fire a real job and watch it run
    python tools/test_service_trigger.py /path/to/scan.ply
    python tools/test_service_trigger.py /path/to/scan.ply --start-from ransac
    python tools/test_service_trigger.py /path/to/run_folder --start-from region

    # Different service URL or port
    python tools/test_service_trigger.py /path/to/scan.ply --url http://localhost:9000

What this proves
----------------
Running this script end-to-end (status → "done") confirms:
  ✓  POST /jobs is reachable and returns a job_id
  ✓  The service successfully spawns run_pipeline.py --input ... --start-from ...
  ✓  run_pipeline.py accepts headless flags and runs non-interactively
  ✓  The pipeline writes <scan_root>/result/<base>_rooms.json on completion
  ✓  The service discovers that file via .run_timestamp and reads it
  ✓  GET /jobs/{id}/results returns the merged rooms payload
  ✓  The full contract the backend team will call actually works
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


# ── Colours (graceful fallback on terminals that don't support ANSI) ─────────

def _fmt(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m"

def green(t):  return _fmt("32", t)
def yellow(t): return _fmt("33", t)
def red(t):    return _fmt("31", t)
def bold(t):   return _fmt("1",  t)
def dim(t):    return _fmt("2",  t)


# ── HTTP helpers (stdlib only — no requests dependency) ──────────────────────

def _post(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def _wait_for_service(base_url: str, retries: int = 12, interval: float = 2.5):
    """Block until /health responds or give up."""
    print(dim(f"  Waiting for service at {base_url} …"))
    for attempt in range(retries):
        try:
            body = _get(f"{base_url}/health")
            if body.get("status") == "ok":
                print(green(f"  Service ready  (pipeline root: {body['pipeline_root']})"))
                return
        except Exception:
            pass
        time.sleep(interval)
    print(red(f"\n  ERROR: service at {base_url} did not respond after "
               f"{retries * interval:.0f}s.\n"
               f"  Start it with:  uvicorn pipeline_service:app --port 8000"))
    sys.exit(1)


# ── Trigger and poll ─────────────────────────────────────────────────────────

def run_trigger_test(base_url: str, file_path: str, start_from: str,
                     options: dict, poll_interval: float):

    print()
    print(bold("─" * 60))
    print(bold("  Pipeline Service Trigger Test"))
    print(bold("─" * 60))
    print(f"  Service :  {base_url}")
    print(f"  Input   :  {file_path}")
    print(f"  Entry   :  {start_from}")
    if options:
        print(f"  Options :  {options}")
    print()

    _wait_for_service(base_url)

    # ── Submit job ─────────────────────────────────────────────────────
    print(f"\n{bold('[ 1 / 3 ]')}  Submitting job …")
    try:
        body = _post(f"{base_url}/jobs", {
            "file_path": file_path,
            "start_from": start_from,
            "options": options,
        })
    except urllib.error.HTTPError as e:
        detail = json.loads(e.read()).get("detail", e.reason)
        print(red(f"\n  ERROR {e.code}: {detail}"))
        sys.exit(1)

    job_id = body["job_id"]
    print(green(f"  Job accepted   job_id = {job_id}"))
    print(dim(f"  Submitted at: {body['submitted_at']}"))

    # ── Poll ───────────────────────────────────────────────────────────
    print(f"\n{bold('[ 2 / 3 ]')}  Polling status  (every {poll_interval:.0f}s) …")
    last_status = None
    started_at = time.monotonic()
    dots = 0

    while True:
        try:
            job = _get(f"{base_url}/jobs/{job_id}")
        except Exception as e:
            print(red(f"\n  Poll failed: {e}"))
            sys.exit(1)

        status = job["status"]

        if status != last_status:
            elapsed = time.monotonic() - started_at
            marker = {"queued": dim, "running": yellow, "done": green,
                      "failed": red}.get(status, str)
            print(f"\n  {marker(status.upper())}  (+{elapsed:.1f}s)", end="", flush=True)
            last_status = status
            dots = 0
        else:
            print(".", end="", flush=True)
            dots += 1

        if status == "done":
            elapsed = time.monotonic() - started_at
            print()
            print(green(f"\n  Pipeline complete in {job.get('processing_seconds', elapsed):.1f}s"))
            break

        if status == "failed":
            print()
            print(red(f"\n  Pipeline FAILED"))
            print(red(f"  Error: {job.get('error', 'unknown')}"))
            # Show tail of log file if referenced in the error message
            error_msg = job.get("error", "")
            if ".log" in error_msg:
                log_path = error_msg.split("See ")[-1].rstrip(".")
                print(dim(f"\n  Log tail ({log_path}):"))
                try:
                    # The service writes logs as UTF-8 (see pipeline_service.py).
                    # ``errors="replace"`` keeps the tail readable even if the
                    # log is mid-write or contains odd bytes.
                    with open(log_path, encoding="utf-8", errors="replace") as f:
                        lines = f.readlines()
                    for line in lines[-30:]:
                        print(dim("    " + line.rstrip()))
                except OSError:
                    print(dim("    (log not readable from this machine)"))
            sys.exit(1)

        time.sleep(poll_interval)

    # ── Fetch results ──────────────────────────────────────────────────
    print(f"\n{bold('[ 3 / 3 ]')}  Fetching results …")
    try:
        results = _get(f"{base_url}/jobs/{job_id}/results")
    except Exception as e:
        print(red(f"  ERROR fetching results: {e}"))
        sys.exit(1)

    summary = results.get("summary") or {}
    data    = results.get("data")   or {}

    print()
    print(bold("  ── Summary ──────────────────────────────────────"))
    print(f"  Storeys       : {summary.get('n_storeys', '?')}")
    print(f"  Rooms total   : {summary.get('total_rooms', '?')}")
    print(f"  Area total    : {summary.get('total_area_m2', '?')} m²")
    print(f"  Result file   : {results.get('result_path', '?')}")
    if results.get('run_folder'):
        print(f"  Run folder    : {results['run_folder']}")
    print(f"  Processing    : {results.get('processing_seconds', '?')}s")

    storeys = data.get("storeys", [])
    if storeys:
        print()
        print(bold("  ── Per-storey breakdown ─────────────────────────"))
        for s in storeys:
            print(f"  Storey {s['storey_index']}  →  "
                  f"{s['n_rooms']} rooms,  {s['area_m2']:.1f} m²")
            for i, r in enumerate(s.get("rooms", [])[:5], 1):
                print(dim(f"    room {i:02d}:  {r.get('area_m2', 0):.2f} m²"))
            if len(s.get("rooms", [])) > 5:
                print(dim(f"    … and {len(s['rooms']) - 5} more rooms"))

    print()
    print(bold("─" * 60))
    print(green(bold("  TRIGGER TEST PASSED")))
    print(bold("─" * 60))
    print()
    print(dim("  The backend team can replicate this with:"))
    print(dim(f"  POST {base_url}/jobs"))
    payload_example = json.dumps({
        "file_path": file_path,
        "start_from": start_from,
        "options": options or {"region_growing_mode": "bottleneck_off"},
    }, indent=4)
    for line in payload_example.splitlines():
        print(dim(f"    {line}"))
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse():
    p = argparse.ArgumentParser(
        description="Trigger test for pipeline_service.py — POSTs a real job "
                    "and polls until complete.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python tools/test_service_trigger.py /data/office.ply\n"
            "  python tools/test_service_trigger.py /data/office_preprocessed.ply "
            "--start-from ransac\n"
            "  python tools/test_service_trigger.py /data/run_2026-05-12 "
            "--start-from region\n"
        ),
    )
    p.add_argument("file_path",
                   help="Absolute path to the scan file or run folder.")
    p.add_argument("--start-from", dest="start_from",
                   choices=("preprocess", "ransac", "region"),
                   default="preprocess",
                   help="Pipeline entry point (default: preprocess).")
    p.add_argument("--url", default="http://localhost:8000",
                   help="Service base URL (default: http://localhost:8000).")
    p.add_argument("--region-mode",
                   choices=("bottleneck_off", "bottleneck_on", "watershed"),
                   default="bottleneck_off",
                   help="Region growing mode passed to the pipeline.")
    p.add_argument("--voxel-size", type=float, default=None,
                   help="Override voxel size in metres (default: auto).")
    p.add_argument("--poll", type=float, default=15.0,
                   help="Poll interval in seconds (default: 15).")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    options = {"region_growing_mode": args.region_mode}
    if args.voxel_size is not None:
        options["voxel_size"] = args.voxel_size

    run_trigger_test(
        base_url=args.url.rstrip("/"),
        file_path=args.file_path,
        start_from=args.start_from,
        options=options,
        poll_interval=args.poll,
    )
