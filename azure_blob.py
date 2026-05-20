"""
azure_blob.py — minimal Azure Blob Storage adapter for ``pipeline_service.py``.

The pipeline service and the platform's backend exchange scans through a shared
Azure Storage account, exactly the same way the Potree conversion service does.
This module wraps the bits of ``azure-storage-blob`` we actually use:

* ``download_to_file``   ``{container}/{blob}`` → local path (streaming)
* ``upload_from_file``   local path → ``{container}/{blob}`` (streaming)
* ``delete_if_exists``   remove a blob; tolerate missing
* ``blob_exists``        existence probe used by the health check
* ``service_ping``       cheap account-level call for ``/health``

The client is created from ``AZURE_STORAGE_CONNECTION_STRING``. We never need
the account key directly — the connection string carries it (and the endpoint),
which lets Azurite work locally with the same code.

All SDK calls are synchronous; ``pipeline_service.py`` invokes them through
``asyncio.to_thread`` so the FastAPI event loop never blocks on network IO.
"""

from __future__ import annotations

import os
from typing import Optional

from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import BlobServiceClient


class AzureBlobConfigError(RuntimeError):
    """Raised when ``AZURE_STORAGE_CONNECTION_STRING`` is missing or unusable."""


class BlobNotFound(FileNotFoundError):
    """Raised when a download targets a blob that does not exist."""


class BlobStorage:
    """Thin wrapper around ``BlobServiceClient`` scoped to this service.

    Construct once per process; ``BlobServiceClient`` already pools HTTP
    connections internally, so a single instance is the recommended pattern.
    """

    def __init__(self, connection_string: Optional[str] = None) -> None:
        conn = connection_string or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        if not conn:
            raise AzureBlobConfigError(
                "AZURE_STORAGE_CONNECTION_STRING is not set. The pipeline service "
                "cannot reach blob storage without it."
            )
        try:
            self._client = BlobServiceClient.from_connection_string(conn)
        except Exception as e:
            raise AzureBlobConfigError(
                f"Failed to construct BlobServiceClient from connection string: {e!r}"
            ) from e

    # ── Core operations ────────────────────────────────────────────────────

    def download_to_file(self, container: str, blob_path: str, local_path: str) -> None:
        """Stream ``{container}/{blob_path}`` to ``local_path``.

        Raises ``BlobNotFound`` if the source blob does not exist (matching the
        Potree service's ``"The file ... does not exist in container ..."``
        error phrasing).
        """
        blob = self._client.get_blob_client(container=container, blob=blob_path)
        if not blob.exists():
            raise BlobNotFound(
                f'The file "{blob_path}" does not exist in container "{container}"'
            )
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        # ``download_blob().readinto`` streams in chunks — never loads the
        # whole scan into memory. Critical for multi-GB LCC files.
        with open(local_path, "wb") as f:
            blob.download_blob().readinto(f)

    def upload_from_file(
        self,
        container: str,
        blob_path: str,
        local_path: str,
        *,
        overwrite: bool = True,
    ) -> None:
        """Stream ``local_path`` to ``{container}/{blob_path}``."""
        blob = self._client.get_blob_client(container=container, blob=blob_path)
        with open(local_path, "rb") as f:
            blob.upload_blob(f, overwrite=overwrite)

    def delete_if_exists(self, container: str, blob_path: str) -> bool:
        """Delete a blob if present. Returns ``True`` if it was deleted."""
        blob = self._client.get_blob_client(container=container, blob=blob_path)
        try:
            blob.delete_blob()
            return True
        except ResourceNotFoundError:
            return False

    def blob_exists(self, container: str, blob_path: str) -> bool:
        return self._client.get_blob_client(container=container, blob=blob_path).exists()

    # ── Health check ───────────────────────────────────────────────────────

    def service_ping(self) -> None:
        """Cheap account-level call. Raises on any connectivity/auth failure.

        ``get_account_information`` is HEAD-like — no listing, no data transfer.
        """
        self._client.get_account_information()


def join_blob_path(prefix: str, name: str) -> str:
    """Build a blob path from a prefix and a leaf name.

    Strips a trailing slash from ``prefix`` and a leading slash from ``name``
    so callers don't have to think about it. Empty ``prefix`` is allowed and
    returns ``name`` unchanged.
    """
    prefix = (prefix or "").rstrip("/")
    name = name.lstrip("/")
    return f"{prefix}/{name}" if prefix else name
