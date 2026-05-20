"""
mock_backend.py — minimal stand-in for amp2-backend.

Used for end-to-end testing of ``pipeline_service.py`` without needing the
real platform backend. Exposes the single endpoint the pipeline POSTs to
when a job finishes:

    POST /segmentation-service/hooks/on-end

Each received callback is stored in memory and exposed via ``GET /received``
so a driver script (``tools/e2e_blob_test.py``) can poll for delivery.

Run
---
::

    # In one terminal:
    set APP_API_KEY=dev-secret                  # Windows (cmd)
    # or:  export APP_API_KEY=dev-secret        # WSL / bash
    uvicorn tools.mock_backend:app --host 0.0.0.0 --port 4000

Then point the pipeline service at this mock:

    set MAIN_BACKEND_ENDPOINT=http://localhost:4000

When ``APP_API_KEY`` is set here, this mock enforces the same Bearer auth
amp2-backend would — useful for verifying the pipeline sends the right
header. Leave it unset for a permissive mock.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException, status

app = FastAPI(title="Mock amp2-backend (e2e testing)", version="0.1.0")

# Most-recent callbacks, oldest first. Capped to avoid unbounded growth in
# long-running test sessions.
_RECEIVED: list[dict[str, Any]] = []
_MAX_HISTORY = 200


def _check_auth(authorization: Optional[str]) -> None:
    expected = os.environ.get("APP_API_KEY", "").strip()
    if not expected:
        return  # Permissive when unset.
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Forbidden")
    if authorization[len("Bearer "):].strip() != expected:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Forbidden")


@app.get("/")
async def root() -> dict[str, str]:
    return {"name": app.title, "version": app.version}


@app.post("/segmentation-service/hooks/on-end")
async def on_end(
    payload: dict[str, Any],
    authorization: Optional[str] = Header(default=None),
) -> dict[str, bool]:
    _check_auth(authorization)
    record = {
        "received_at_ms": int(time.time() * 1000),
        "payload": payload,
    }
    _RECEIVED.append(record)
    if len(_RECEIVED) > _MAX_HISTORY:
        del _RECEIVED[: len(_RECEIVED) - _MAX_HISTORY]

    info = payload.get("info", {}) or {}
    data = payload.get("data", {}) or {}
    print(
        f"[mock-backend] on-end received: "
        f"jobId={info.get('jobId')!r} "
        f"status={info.get('status')!r} "
        f"file={data.get('file')!r} "
        f"prefix={data.get('prefix')!r} "
        f"failedReason={info.get('failedReason')!r}",
        flush=True,
    )
    return {"ok": True}


@app.get("/received")
async def received() -> list[dict[str, Any]]:
    """Return every callback received so far, oldest first."""
    return _RECEIVED


@app.delete("/received")
async def clear_received() -> dict[str, int]:
    """Clear the callback history. Useful between test runs."""
    n = len(_RECEIVED)
    _RECEIVED.clear()
    return {"cleared": n}
