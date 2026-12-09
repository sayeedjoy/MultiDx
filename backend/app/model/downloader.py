"""Download model files from their S3 URLs.

Model binaries are not stored in the repo or the Docker image. Each model's URL
comes from an environment variable named in the registry (for example
PCOS_MODEL_URL). A file is downloaded the first time it is needed and reused
until the container's filesystem is reset.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from app.model.registry import ModelConfig

logger = logging.getLogger(__name__)

# Seconds to wait on the connection or on any single read, not the whole download.
_SOCKET_TIMEOUT = int(os.getenv("MODEL_DOWNLOAD_TIMEOUT_SECONDS", "60"))
_CHUNK_SIZE = 1024 * 1024

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class ModelDownloadError(RuntimeError):
    """Raised when a model file cannot be downloaded."""


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def ensure_model_file(config: ModelConfig, destination: Path) -> Path:
    """Make sure the model file exists at `destination`, downloading it if missing."""
    with _lock_for(config.key):
        if destination.exists():
            return destination

        url = config.download_url
        if not url:
            raise ModelDownloadError(
                f"Model file for '{config.key}' is missing at {destination} and "
                f"{config.url_env} is not set."
            )

        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        logger.info("Downloading model '%s' from %s", config.key, url)
        try:
            with urlopen(url, timeout=_SOCKET_TIMEOUT) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, _CHUNK_SIZE)
        except (URLError, OSError) as exc:
            partial.unlink(missing_ok=True)
            raise ModelDownloadError(
                f"Failed to download model '{config.key}' from {url}: {exc}"
            ) from exc

        # Move into place only once complete, so a failed download never
        # leaves a truncated file that looks valid on the next start.
        os.replace(partial, destination)
        logger.info(
            "Model '%s' downloaded to %s (%d bytes)",
            config.key,
            destination,
            destination.stat().st_size,
        )
        return destination
