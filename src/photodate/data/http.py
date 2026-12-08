"""A polite, throttled, retrying HTTP client shared by all source adapters.

- Enforces a minimum interval between requests (thread-safe), so a source's
  published rate limit is respected even with concurrent workers.
- Retries transient failures (429/5xx, connection resets) with exponential
  backoff and honours ``Retry-After``.
- Sends a descriptive User-Agent with a contact URL, as required by the
  Wikimedia User-Agent policy and good practice everywhere else.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from photodate import __version__

DEFAULT_MAX_BYTES = 60 * 1024 * 1024  # refuse single downloads larger than 60 MB


class DownloadTooLargeError(RuntimeError):
    pass


def build_user_agent(contact_url: str) -> str:
    """``<client>/<version> (<contact>) <library>/<version>`` per Wikimedia policy."""
    contact = os.environ.get("PHOTODATE_CONTACT", contact_url)
    return (
        f"photodate/{__version__} (CS 441 academic research; +{contact}) "
        f"python-requests/{requests.__version__}"
    )


class PoliteSession:
    def __init__(
        self,
        *,
        user_agent: str,
        min_interval_s: float,
        timeout_s: float = 30.0,
        max_retries: int = 5,
        backoff_factor: float = 1.5,
        pool_size: int = 8,
    ) -> None:
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._next_allowed = 0.0

        retry = Retry(
            total=max_retries,
            connect=max_retries,
            read=max_retries,
            status=max_retries,
            backoff_factor=backoff_factor,
            backoff_max=120,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "HEAD"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=pool_size, pool_maxsize=pool_size)
        self._session = requests.Session()
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        self._session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip"})

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            self._next_allowed = max(now, self._next_allowed) + self.min_interval_s
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        self._throttle()
        kwargs.setdefault("timeout", self.timeout_s)
        return self._session.get(url, **kwargs)

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        response = self.get(url, params=params)
        response.raise_for_status()
        return response.json()

    def get_bytes(self, url: str, *, max_bytes: int = DEFAULT_MAX_BYTES) -> bytes:
        """Download a file body, refusing anything larger than ``max_bytes``."""
        with self.get(url, stream=True) as response:
            response.raise_for_status()
            declared = response.headers.get("Content-Length")
            if declared is not None and int(declared) > max_bytes:
                raise DownloadTooLargeError(f"{url}: {declared} bytes > {max_bytes}")
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=1 << 16):
                total += len(chunk)
                if total > max_bytes:
                    raise DownloadTooLargeError(f"{url}: exceeded {max_bytes} bytes")
                chunks.append(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> PoliteSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
