"""The human-baseline web page: one local user dates photos one at a time.

Standard library only (``http.server``). Routes:

- ``GET /``: the page (``page.html``, inline CSS and JS).
- ``GET /api/state``: ``{total, answered, next, min_year, max_year}``.
- ``GET /photo/<i>``: JPEG bytes of the i-th sampled photo (0-based).
- ``POST /api/guess`` ``{"index": i, "year": y}``: record or overwrite a guess.
- ``POST /api/undo`` ``{}``: remove the most recent guess.

Nothing that identifies a photo (id, source, title, label) ever reaches the
client: photos are addressed by sample position only, their embedded comments
are stripped (``photodate.human.jpeg``) and responses carry no file names or
validators. Requests must name this server in ``Host`` (blocks DNS rebinding)
and POSTs must be JSON (a cross-site form cannot send that without a CORS
preflight, which this server never grants).
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from photodate.human.jpeg import strip_metadata
from photodate.human.store import GuessError, GuessStore, Progress

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 1024
_DRAIN_LIMIT = 64 * 1024  # larger bodies are not even read
_PHOTO_ROUTE = re.compile(r"/photo/([0-9]{1,6})")
_INLINE_BLOCK = re.compile(r"<(script|style)>(.*?)</\1>", re.DOTALL)
_COMMON_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def load_page() -> str:
    """The page template shipped with this package."""
    return resources.files("photodate.human").joinpath("page.html").read_text(encoding="utf-8")


def content_security_policy(page: str) -> str:
    """A CSP that allows exactly the page's inline ``<script>`` and ``<style>`` blocks."""
    sources: dict[str, list[str]] = {"script": [], "style": []}
    for kind, body in _INLINE_BLOCK.findall(page):
        digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode("ascii")
        sources[kind].append(f"'sha256-{digest}'")
    script = " ".join(sources["script"]) or "'none'"
    style = " ".join(sources["style"]) or "'none'"
    return "; ".join(
        [
            "default-src 'none'",
            "img-src 'self'",
            "connect-src 'self'",
            f"script-src {script}",
            f"style-src {style}",
            "base-uri 'none'",
            "form-action 'none'",
            "frame-ancestors 'none'",
        ]
    )


def load_photos(image_paths: Sequence[Path]) -> list[bytes]:
    """Read every sampled image up front (fails fast if one is missing), metadata stripped."""
    missing = [p for p in image_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} sampled images are missing (e.g. {missing[0]}); "
            "the images under data/ must match metadata/photos.csv"
        )
    return [strip_metadata(p.read_bytes()) for p in image_paths]


class BaselineApp:
    """Request-independent state: the guesses, the photos and when each was shown."""

    def __init__(self, store: GuessStore, photos: Sequence[bytes]) -> None:
        if len(photos) != len(store):
            raise ValueError(f"{len(photos)} photos for a sample of {len(store)}")
        self.store = store
        self.photos = tuple(photos)
        self.page = load_page().encode("utf-8")
        self.csp = content_security_policy(self.page.decode("utf-8"))
        self._served_at: dict[int, float] = {}
        self._lock = threading.Lock()

    def state(self, progress: Progress | None = None) -> dict[str, Any]:
        progress = progress or self.store.progress()
        return {
            "total": progress.total,
            "answered": progress.answered,
            "next": progress.next_index,
            "min_year": self.store.min_year,
            "max_year": self.store.max_year,
        }

    def photo(self, index: int) -> bytes:
        """The photo at ``index``; starts its answer timer."""
        with self._lock:
            self._served_at[index] = time.monotonic()
        return self.photos[index]

    def guess(self, index: object, year: object) -> dict[str, Any]:
        order = self.store.check_index(index)
        self.store.check_year(year)
        with self._lock:
            served = self._served_at.get(order)
        seconds = None if served is None else round(time.monotonic() - served, 2)
        progress = self.store.record(order, year, seconds)
        with self._lock:
            # A later answer for this photo is only timed if the photo is shown again.
            if self._served_at.get(order) == served:
                self._served_at.pop(order, None)
        return self.state(progress)

    def undo(self) -> dict[str, Any]:
        undone, progress = self.store.undo()
        payload = self.state(progress)
        payload["undone"] = (
            None if undone is None else {"index": undone.order, "year": undone.guess_year}
        )
        return payload


class BaselineServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` bound to loopback, carrying the ``BaselineApp``."""

    daemon_threads = True

    def __init__(self, app: BaselineApp, host: str, port: int) -> None:
        self.app = app
        self.host = host
        super().__init__((host, port), _Handler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"


class _Handler(BaseHTTPRequestHandler):
    def version_string(self) -> str:
        return "photodate"

    # --- plumbing ---------------------------------------------------------------------

    @property
    def app(self) -> BaselineApp:
        return cast(BaselineServer, self.server).app

    def log_message(self, format: str, *args: Any) -> None:
        log.debug("%s %s", self.address_string(), format % args)

    def _send(
        self,
        status: HTTPStatus,
        body: bytes,
        content_type: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in {**_COMMON_HEADERS, **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send(status, body, "application/json")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _host_ok(self) -> bool:
        port = cast(BaselineServer, self.server).port
        host = self.headers.get("Host", "")
        if host in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return True
        self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
        return False

    def _read_body(self) -> bytes | None:
        """The request body, or None after sending an error.

        The body is read before any other check, so error replies never leave
        unread bytes behind (closing on them can reset the client's connection).
        """
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if length < 0:
            self._error(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
            return None
        body = self.rfile.read(min(length, _DRAIN_LIMIT))
        if length > MAX_BODY_BYTES:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
            return None
        return body

    def _parse_json(self, body: bytes) -> dict[str, Any] | None:
        """``body`` as a JSON object, or None after sending an error."""
        content_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send Content-Type: application/json")
            return None
        try:
            payload = json.loads(body or b"{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(HTTPStatus.BAD_REQUEST, "body is not valid JSON")
            return None
        if not isinstance(payload, dict):
            self._error(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
            return None
        return payload

    # --- routes -----------------------------------------------------------------------

    def do_GET(self) -> None:
        if not self._host_ok():
            return
        path = urlsplit(self.path).path
        if path == "/":
            self._send(
                HTTPStatus.OK,
                self.app.page,
                "text/html; charset=utf-8",
                {"Content-Security-Policy": self.app.csp, "X-Frame-Options": "DENY"},
            )
        elif path == "/api/state":
            self._json(self.app.state())
        elif (match := _PHOTO_ROUTE.fullmatch(path)) and int(match[1]) < len(self.app.photos):
            self._send(HTTPStatus.OK, self.app.photo(int(match[1])), "image/jpeg")
        else:
            self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:
        body = self._read_body()
        if body is None or not self._host_ok():
            return
        path = urlsplit(self.path).path
        if path not in {"/api/guess", "/api/undo"}:
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        payload = self._parse_json(body)
        if payload is None:
            return
        try:
            if path == "/api/undo":
                if payload:
                    raise GuessError("undo takes an empty JSON object")
                self._json(self.app.undo())
                return
            if set(payload) != {"index", "year"}:
                raise GuessError('body must be exactly {"index": <int>, "year": <int>}')
            self._json(self.app.guess(payload["index"], payload["year"]))
        except GuessError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except OSError:
            log.exception("could not save guesses")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "could not save; see the terminal")
