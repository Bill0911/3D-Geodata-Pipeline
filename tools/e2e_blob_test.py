"""
e2e_blob_test.py — drive a full blob-mode round trip against the pipeline.

This script does what amp2-backend would do in production:

  1. Upload a scan file to Azure Blob Storage at ``{container}/{prefix}/{file}``.
  2. POST to ``${PIPELINE_URL}/hooks/new-segmentation-job`` with the same
     payload shape Potree's processing service receives.
  3. (Optional) Poll the mock backend for the on-end callback to confirm
     end-to-end delivery.
  4. (Optional) Verify ``{container}/{prefix}/<base>_rooms.json`` exists in
     Azure and download a copy locally.

Prerequisites
-------------
* Azurite running (or any Azure account)            ``AZURE_STORAGE_CONNECTION_STRING``
* Pipeline service running on ``--pipeline-url``    ``APP_API_KEY`` matches both ends
* Mock backend running on ``--mock-backend-url``    (optional, only if --wait > 0)

Run
---
::

    # Defaults: pipeline on :8000, mock backend on :4000, wait 20 min
    python tools/e2e_blob_test.py \\
        --scan /mnt/c/Users/dober/Desktop/scans/floor3.las \\
        --container client-abc \\
        --prefix scans/test

    # Skip waiting for callback (just upload + submit and exit)
    python tools/e2e_blob_test.py --scan ... --wait 0

    # Larger wait window for long scans
    python tools/e2e_blob_test.py --scan ... --wait 1800
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional


# ── Colours (graceful fallback on terminals that don't support ANSI) ─────────

def _fmt(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m"


def _ok(text: str) -> str:    return _fmt("32", text)   # green
def _err(text: str) -> str:   return _fmt("31", text)   # red
def _warn(text: str) -> str:  return _fmt("33", text)   # yellow
def _dim(text: str) -> str:   return _fmt("2", text)    # dim


def _die(msg: str) -> None:
    print(_err(f"[fatal] {msg}"), file=sys.stderr)
    sys.exit(1)


# ── Args ────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--scan", required=True,
                   help="Local path to a .las / .laz / .lcc file")
    p.add_argument("--container", required=True,
                   help="Azure container name (created on demand)")
    p.add_argument("--prefix", default="e2e/test",
                   help="Folder path inside the container (default: e2e/test)")
    p.add_argument("--pipeline-url", default="http://localhost:8000",
                   help="Base URL of the pipeline service")
    p.add_argument("--mock-backend-url", default="http://localhost:4000",
                   help="Mock backend URL; pass '' to skip polling for the callback")
    p.add_argument("--wait", type=int, default=1200,
                   help="Seconds to wait for the on-end callback (default 1200)")
    p.add_argument("--type", choices=["las", "laz", "lcc"], default=None,
                   help="Override input type; defaults to the file extension")
    p.add_argument("--project-id", default=None,
                   help="Passthrough projectId used to correlate the callback "
                        "(default: derived from scan filename + timestamp)")
    p.add_argument("--download-result", metavar="DIR",
                   help="After success, download <base>_rooms.json to this dir")
    return p.parse_args()


# ── Steps ────────────────────────────────────────────────────────────────────

def _upload_scan(scan_path: Path, container: str, prefix: str) -> str:
    from azure.storage.blob import BlobServiceClient
    from azure.core.exceptions import ResourceExistsError

    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip()
    if not conn:
        _die("AZURE_STORAGE_CONNECTION_STRING is not set in this shell")

    svc = BlobServiceClient.from_connection_string(conn)
    try:
        svc.create_container(container)
        print(_dim(f"[upload] created container {container!r}"))
    except ResourceExistsError:
        pass
    blob_path = f"{prefix.rstrip('/')}/{scan_path.name}".lstrip("/")
    blob = svc.get_blob_client(container=container, blob=blob_path)
    size_mb = scan_path.stat().st_size / 1e6
    print(f"[upload] {scan_path.name} ({size_mb:.1f} MB) → "
          f"{container}/{blob_path}")
    started = time.monotonic()
    with open(scan_path, "rb") as f:
        blob.upload_blob(f, overwrite=True)
    print(_ok(f"[upload] done in {time.monotonic() - started:.1f}s"))
    return blob_path


def _submit(
    pipeline_url: str,
    payload: dict[str, Any],
) -> None:
    import httpx
    api_key = os.environ.get("APP_API_KEY", "").strip()
    if not api_key:
        _die("APP_API_KEY is not set in this shell — the pipeline will reject "
             "the request with 503")
    url = f"{pipeline_url.rstrip('/')}/hooks/new-segmentation-job"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    print(f"[submit] POST {url}")
    print(_dim(f"[submit] payload: {payload}"))
    r = httpx.post(url, json=payload, headers=headers, timeout=30.0)
    if r.status_code != 200:
        _die(f"submit failed: {r.status_code} {r.text}")
    print(_ok(f"[submit] {r.status_code} {r.text.strip()}"))


def _wait_for_callback(
    mock_url: str,
    project_id: str,
    timeout_s: int,
) -> Optional[dict[str, Any]]:
    """Poll the mock backend until a callback with the matching projectId
    arrives, or the timeout elapses. Returns the callback record or ``None``."""
    import httpx
    url = f"{mock_url.rstrip('/')}/received"
    started = time.monotonic()
    last_count = -1
    while time.monotonic() - started < timeout_s:
        try:
            r = httpx.get(url, timeout=10.0)
            r.raise_for_status()
            records = r.json()
        except httpx.HTTPError as e:
            print(_warn(f"[wait] mock backend unreachable: {e!r}; retrying"))
            time.sleep(5)
            continue
        if len(records) != last_count:
            last_count = len(records)
            print(_dim(f"[wait] mock has {len(records)} callback(s) recorded"))
        for rec in reversed(records):
            data = (rec.get("payload") or {}).get("data") or {}
            if data.get("projectId") == project_id:
                return rec
        elapsed = int(time.monotonic() - started)
        print(_dim(f"[wait] {elapsed}s elapsed — no matching callback yet"))
        time.sleep(5)
    return None


def _verify_result_blob(
    container: str, prefix: str, base: str,
) -> Optional[bytes]:
    """Check that ``<base>_rooms.json`` is in Azure; return its bytes if so."""
    from azure.storage.blob import BlobServiceClient
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip()
    svc = BlobServiceClient.from_connection_string(conn)
    blob_path = f"{prefix.rstrip('/')}/{base}_rooms.json".lstrip("/")
    blob = svc.get_blob_client(container=container, blob=blob_path)
    if not blob.exists():
        print(_err(f"[verify] expected blob NOT found: {container}/{blob_path}"))
        return None
    print(_ok(f"[verify] found {container}/{blob_path}"))
    return blob.download_blob().readall()


def _download_room_map_pngs(
    container: str, prefix: str, base: str, out_dir: Path,
) -> list[Path]:
    """Download every room-map PNG produced by the run.

    Matches ``<base>_room_map.png`` (single-storey) and
    ``<base>_storey_N_room_map.png`` (multi-storey). PNGs are an optional
    artifact — if none are present, this is not an error.
    """
    from azure.storage.blob import BlobServiceClient
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip()
    svc = BlobServiceClient.from_connection_string(conn)
    container_client = svc.get_container_client(container)

    prefix_path = f"{prefix.rstrip('/')}/" if prefix else ""
    downloaded: list[Path] = []
    for blob in container_client.list_blobs(name_starts_with=prefix_path):
        leaf = blob.name.rsplit("/", 1)[-1]
        if leaf.startswith(f"{base}_") and leaf.endswith(".png"):
            out_path = out_dir / leaf
            client = container_client.get_blob_client(blob.name)
            with open(out_path, "wb") as f:
                client.download_blob().readinto(f)
            downloaded.append(out_path)
    return downloaded


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    args = _parse_args()
    scan_path = Path(args.scan).resolve()
    if not scan_path.is_file():
        _die(f"scan not found: {scan_path}")

    file_type = (args.type or scan_path.suffix.lstrip(".").lower())
    if file_type not in ("las", "laz", "lcc"):
        _die(f"unsupported type: {file_type!r}")

    project_id = args.project_id or f"e2e-{scan_path.stem}-{int(time.time())}"
    print(_dim(f"[e2e] projectId = {project_id}"))

    # 1. Upload
    _upload_scan(scan_path, args.container, args.prefix)

    # 2. Submit
    payload = {
        "type": file_type,
        "container": args.container,
        "prefix": args.prefix,
        "file": scan_path.name,
        "projectId": project_id,
        "uploadedBy": "e2e-blob-test",
    }
    _submit(args.pipeline_url, payload)

    # 3. Wait for callback (optional)
    if args.wait <= 0 or not args.mock_backend_url:
        print(_warn("[e2e] skipping callback wait (--wait 0 or no mock URL)"))
        print(_ok("[e2e] submission succeeded; pipeline is processing in the "
                  "background. Watch its log to see progress."))
        return 0

    print(f"[wait] polling {args.mock_backend_url} for up to {args.wait}s …")
    record = _wait_for_callback(args.mock_backend_url, project_id, args.wait)
    if record is None:
        _die(f"no callback received within {args.wait}s")

    info = record["payload"]["info"]
    status_str = info.get("status")
    print(_dim(f"[callback] full payload: {record['payload']}"))

    if status_str != "completed":
        print(_err(f"[done] pipeline reported FAILED: "
                   f"{info.get('failedReason')}"))
        return 1

    # 4. Verify the result blob is where the contract says it should be
    base, _ext = os.path.splitext(scan_path.name)
    result_bytes = _verify_result_blob(args.container, args.prefix, base)
    if result_bytes is None:
        return 1

    if args.download_result:
        out_dir = Path(args.download_result).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{base}_rooms.json"
        out_path.write_bytes(result_bytes)
        print(_ok(f"[download] saved {len(result_bytes)} bytes to {out_path}"))

        # Room-map PNGs are best-effort — absence is not a failure.
        pngs = _download_room_map_pngs(
            args.container, args.prefix, base, out_dir,
        )
        if pngs:
            for p in pngs:
                print(_ok(f"[download] saved room map: {p}"))
        else:
            print(_warn("[download] no room-map PNG found in the prefix"))

    print(_ok("\n[done] full round trip successful."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
