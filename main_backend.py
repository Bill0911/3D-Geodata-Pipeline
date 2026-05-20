"""
main_backend.py — outbound callback to amp2-backend (the platform's main API).

When a segmentation job finishes — success or failure — the pipeline service
notifies the platform by POSTing to ``${MAIN_BACKEND_ENDPOINT}/segmentation-
service/hooks/on-end``. The envelope mirrors the Potree conversion service's
contract so the backend can reuse its existing on-end handler shape:

    {
      "data": { ...the original job submission, including passthrough fields },
      "info": {
        "jobId":        "<uuid>",
        "status":       "completed" | "failed",
        "failedReason": "<string>" | null,
        "addedOn":      <ms since epoch>,
        "startedOn":    <ms since epoch> | null,
        "finishedOn":   <ms since epoch> | null
      }
    }

Retry policy
------------
5 attempts, exponential backoff, retried on network errors and HTTP 5xx
responses — same shape Potree's ``axios-retry`` config uses. We do not retry
on 4xx; if the backend rejects the payload, retrying won't help.

If ``MAIN_BACKEND_ENDPOINT`` is unset the send is a no-op so the service can
run standalone in dev (matches Potree's behavior described in INTEGRATION.md).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

_log = logging.getLogger("pipeline_service.callback")

_CALLBACK_PATH = "/segmentation-service/hooks/on-end"
_MAX_ATTEMPTS = 5
_TIMEOUT_S = 30.0


def _should_retry(exc: BaseException) -> bool:
    """Retry on network errors and 5xx; don't retry on 4xx."""
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return False


def _endpoint() -> Optional[str]:
    raw = os.environ.get("MAIN_BACKEND_ENDPOINT", "").strip()
    return raw.rstrip("/") or None


def _bearer_header() -> dict[str, str]:
    """Same shared-secret pattern Potree uses. Header is omitted when unset
    so a misconfigured dev environment surfaces an obvious 401 from the
    backend rather than silently sending the wrong key."""
    api_key = os.environ.get("APP_API_KEY", "").strip()
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def callback_configured() -> bool:
    """Whether a callback would actually be sent. Used by ``/health``."""
    return _endpoint() is not None


async def send_job_end_signal(
    *,
    job_id: str,
    status: str,
    data: dict[str, Any],
    added_on_ms: Optional[int],
    started_on_ms: Optional[int],
    finished_on_ms: Optional[int],
    failed_reason: Optional[str] = None,
) -> bool:
    """POST the on-end envelope to amp2-backend.

    Returns ``True`` on a 2xx, ``False`` if the callback is disabled, and
    raises ``CallbackError`` if every retry fails. The caller is expected to
    swallow that exception — the pipeline result itself is unaffected by a
    failed callback (the rooms.json is already in blob storage).
    """
    endpoint = _endpoint()
    if endpoint is None:
        _log.info(
            "MAIN_BACKEND_ENDPOINT not set; skipping callback for job %s.",
            job_id,
        )
        return False

    url = f"{endpoint}{_CALLBACK_PATH}"
    payload = {
        "data": data,
        "info": {
            "jobId":        job_id,
            "status":       status,
            "failedReason": failed_reason,
            "addedOn":      added_on_ms,
            "startedOn":    started_on_ms,
            "finishedOn":   finished_on_ms,
        },
    }
    headers = {"Content-Type": "application/json", **_bearer_header()}

    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(_MAX_ATTEMPTS),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            retry=retry_if_exception(_should_retry),
            reraise=True,
        ):
            with attempt:
                async with httpx.AsyncClient(timeout=_TIMEOUT_S) as client:
                    resp = await client.post(url, json=payload, headers=headers)
                    # Raises HTTPStatusError for 4xx/5xx; _should_retry decides
                    # whether tenacity tries again.
                    resp.raise_for_status()
    except RetryError as e:
        raise CallbackError(
            f"Callback to {url} failed after {_MAX_ATTEMPTS} attempts: {e!r}"
        ) from e
    except httpx.HTTPStatusError as e:
        # 4xx — no retry was attempted.
        raise CallbackError(
            f"Callback to {url} rejected with {e.response.status_code}: "
            f"{e.response.text[:300]}"
        ) from e

    _log.info("Callback for job %s (%s) delivered to %s", job_id, status, url)
    return True


class CallbackError(RuntimeError):
    """Raised when the on-end POST cannot be delivered after retries."""
