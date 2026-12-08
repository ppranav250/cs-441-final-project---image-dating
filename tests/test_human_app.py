"""Tests for the human-baseline web server, driven over HTTP on an ephemeral port."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from PIL import Image

from photodate import paths
from photodate.human.app import BaselineApp, BaselineServer, content_security_policy, load_page
from photodate.human.jpeg import strip_metadata
from photodate.human.sampling import write_sample
from photodate.human.store import GuessStore

N = 12
IDS = [f"{'loc' if k % 2 else 'wikimedia'}_{70000 + k}" for k in range(N)]
SECRET = b"Prospect Ave., Bronx, 1992"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "06_human_baseline.py"
JSON = {"Content-Type": "application/json"}


@dataclass
class Reply:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


def make_photo(k: int) -> bytes:
    rng = np.random.default_rng(k)
    buffer = io.BytesIO()
    pixels = rng.integers(0, 255, (40 + k, 32, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(buffer, format="JPEG", comment=SECRET)
    return buffer.getvalue()


PHOTOS = [make_photo(k) for k in range(N)]


def start(guesses_csv: Path) -> tuple[BaselineServer, threading.Thread]:
    store = GuessStore(guesses_csv, IDS, 1860, 1999)
    photos = [strip_metadata(p) for p in PHOTOS]
    server = BaselineServer(BaselineApp(store, photos), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    return server, thread


def stop(server: BaselineServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.fixture
def guesses_csv(tmp_path: Path) -> Path:
    return tmp_path / "human_baseline" / "guesses.csv"


@pytest.fixture
def server(guesses_csv: Path) -> Iterator[BaselineServer]:
    srv, thread = start(guesses_csv)
    yield srv
    stop(srv, thread)


def call(
    server: BaselineServer,
    method: str,
    path: str,
    body: Any = None,
    *,
    raw: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> Reply:
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    if headers is None:
        headers = JSON if data is not None else {}
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.port}{path}", data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return Reply(response.status, dict(response.headers.items()), response.read())
    except urllib.error.HTTPError as err:
        with err:
            return Reply(err.code, dict(err.headers.items()), err.read())


def guess(server: BaselineServer, index: Any, year: Any) -> Reply:
    return call(server, "POST", "/api/guess", {"index": index, "year": year})


def rows(path: Path) -> list[list[str]]:
    return [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()[1:]]


# --- reading --------------------------------------------------------------------------


def test_state_starts_empty(server: BaselineServer) -> None:
    reply = call(server, "GET", "/api/state")
    assert reply.status == 200
    assert reply.headers["Content-Type"] == "application/json"
    assert reply.headers["Cache-Control"] == "no-store"
    assert reply.json() == {
        "total": N,
        "answered": 0,
        "next": 0,
        "min_year": 1860,
        "max_year": 1999,
    }


@pytest.mark.parametrize("index", [0, 5, N - 1])
def test_photo_bytes_and_content_type(server: BaselineServer, index: int) -> None:
    reply = call(server, "GET", f"/photo/{index}?v=3")
    assert reply.status == 200
    assert reply.headers["Content-Type"] == "image/jpeg"
    assert reply.headers["Cache-Control"] == "no-store"
    assert reply.body == strip_metadata(PHOTOS[index])
    assert SECRET not in reply.body
    with Image.open(io.BytesIO(reply.body)) as img:
        assert img.size == (32, 40 + index)


def test_photo_headers_reveal_nothing(server: BaselineServer) -> None:
    reply = call(server, "GET", "/photo/1")
    names = {name.lower() for name in reply.headers}
    assert names <= {
        "server",
        "date",
        "content-type",
        "content-length",
        "cache-control",
        "x-content-type-options",
        "referrer-policy",
        "cross-origin-resource-policy",
    }
    text = " ".join(f"{k}: {v}" for k, v in reply.headers.items()).lower()
    for leak in ("loc", "wikimedia", "commons", "70001", ".jpg", "python"):
        assert leak not in text
    assert not re.search(r"\b1[89]\d\d\b", text)


@pytest.mark.parametrize(
    "path",
    [
        f"/photo/{N}",
        "/photo/-1",
        "/photo/abc",
        "/photo/1.5",
        "/photo/%31",
        "/photo/",
        "/photo/1/",
        "/photo/0x1",
        "/photo/99999999",
        "/photo/../../etc/passwd",
        f"/photo/{IDS[0]}",
        "/data/images/loc/x.jpg",
        "/favicon.ico",
    ],
)
def test_bad_photo_paths_are_404(server: BaselineServer, path: str) -> None:
    reply = call(server, "GET", path)
    assert reply.status == 404
    assert reply.json() == {"error": "not found"}


def test_page_has_no_metadata(server: BaselineServer) -> None:
    reply = call(server, "GET", "/")
    assert reply.status == 200
    assert reply.headers["Content-Type"] == "text/html; charset=utf-8"
    assert reply.headers["Cache-Control"] == "no-store"
    html = reply.body.decode("utf-8")
    assert html == load_page()
    assert html.startswith("<!DOCTYPE html>")
    lowered = html.lower()
    for leak in ("loc_", "wikimedia", "commons", "library of congress", "caption", ".jpg"):
        assert leak not in lowered
    assert not any(photo_id in html for photo_id in IDS)
    assert not re.search(r"\b1[89]\d\d\b", html)  # no years: bounds come from /api/state
    assert not re.search(r"<(script|link|img)[^>]+(src|href)=\"https?:", html)  # self-contained


def test_page_csp_allows_only_its_own_inline_code(server: BaselineServer) -> None:
    reply = call(server, "GET", "/")
    csp = reply.headers["Content-Security-Policy"]
    assert csp == content_security_policy(load_page())
    assert "default-src 'none'" in csp
    assert "unsafe-inline" not in csp
    assert re.search(r"script-src 'sha256-[A-Za-z0-9+/]+=*'", csp)
    assert re.search(r"style-src 'sha256-[A-Za-z0-9+/]+=*'", csp)
    assert reply.headers["X-Frame-Options"] == "DENY"


def test_foreign_host_header_is_refused(server: BaselineServer) -> None:
    reply = call(server, "GET", "/api/state", headers={"Host": "evil.example:80"})
    assert reply.status == 403
    reply = call(server, "GET", "/api/state", headers={"Host": f"localhost:{server.port}"})
    assert reply.status == 200


# --- writing --------------------------------------------------------------------------


def test_guess_is_saved_with_seconds(server: BaselineServer, guesses_csv: Path) -> None:
    call(server, "GET", "/photo/0")
    reply = guess(server, 0, 1923)
    assert reply.status == 200
    assert reply.json() == {
        "total": N,
        "answered": 1,
        "next": 1,
        "min_year": 1860,
        "max_year": 1999,
    }
    [(order, photo_id, year, seconds)] = rows(guesses_csv)
    assert (order, photo_id, year) == ("0", IDS[0], "1923")
    assert 0 <= float(seconds) < 5
    # Answered without the photo being shown (again): the time is unknown.
    guess(server, 0, 1924)
    assert rows(guesses_csv) == [["0", IDS[0], "1924", ""]]


@pytest.mark.parametrize(
    "body",
    [
        {"index": 1, "year": 1859},
        {"index": 1, "year": 2000},
        {"index": 1, "year": "1900"},
        {"index": 1, "year": 1900.5},
        {"index": 1, "year": 1900.0},
        {"index": 1, "year": True},
        {"index": 1, "year": None},
        {"index": N, "year": 1900},
        {"index": -1, "year": 1900},
        {"index": "1", "year": 1900},
        {"index": 1},
        {"year": 1900},
        {"index": 1, "year": 1900, "photo_id": IDS[1]},
        [1, 1900],
        "1900",
    ],
)
def test_invalid_guess_is_400_and_changes_nothing(
    server: BaselineServer, guesses_csv: Path, body: Any
) -> None:
    guess(server, 0, 1900)
    before = guesses_csv.read_bytes()
    reply = call(server, "POST", "/api/guess", body)
    assert reply.status == 400
    assert "error" in reply.json()
    assert guesses_csv.read_bytes() == before
    assert call(server, "GET", "/api/state").json()["answered"] == 1


@pytest.mark.parametrize(
    ("raw", "headers", "status"),
    [
        (b"{not json", JSON, 400),
        (b"\xff\xfe", JSON, 400),
        (b'{"index": 0, "year": 1900}', {"Content-Type": "text/plain"}, 415),
        (b"index=0&year=1900", {"Content-Type": "application/x-www-form-urlencoded"}, 415),
        (b"x" * 2000, JSON, 413),
    ],
)
def test_malformed_requests_are_rejected(
    server: BaselineServer, guesses_csv: Path, raw: bytes, headers: dict[str, str], status: int
) -> None:
    reply = call(server, "POST", "/api/guess", raw=raw, headers=headers)
    assert reply.status == status
    assert not guesses_csv.exists()


def test_unknown_post_route_is_404(server: BaselineServer) -> None:
    assert call(server, "POST", "/api/reset", {}).status == 404


def test_answering_again_overwrites(server: BaselineServer, guesses_csv: Path) -> None:
    guess(server, 0, 1900)
    guess(server, 1, 1910)
    reply = guess(server, 0, 1905)
    assert reply.json()["answered"] == 2
    assert [(r[0], r[2]) for r in rows(guesses_csv)] == [("1", "1910"), ("0", "1905")]


def test_undo_removes_the_latest_guess(server: BaselineServer, guesses_csv: Path) -> None:
    guess(server, 0, 1900)
    guess(server, 1, 1991)
    reply = call(server, "POST", "/api/undo", {})
    assert reply.status == 200
    payload = reply.json()
    assert payload["undone"] == {"index": 1, "year": 1991}
    assert (payload["answered"], payload["next"]) == (1, 1)
    assert [r[0] for r in rows(guesses_csv)] == ["0"]
    call(server, "POST", "/api/undo", {})
    empty = call(server, "POST", "/api/undo", {}).json()
    assert empty["undone"] is None
    assert (empty["answered"], empty["next"]) == (0, 0)
    assert rows(guesses_csv) == []


def test_undo_rejects_a_body(server: BaselineServer) -> None:
    guess(server, 0, 1900)
    assert call(server, "POST", "/api/undo", {"index": 0}).status == 400
    assert call(server, "GET", "/api/state").json()["answered"] == 1


def test_done_state(server: BaselineServer) -> None:
    for index in range(N):
        guess(server, index, 1900 + index)
    state = call(server, "GET", "/api/state").json()
    assert (state["answered"], state["next"]) == (N, None)


def test_concurrent_guesses_are_all_saved(server: BaselineServer, guesses_csv: Path) -> None:
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda i: guess(server, i, 1900 + i), range(N)))
    assert all(r.status == 200 for r in replies)
    assert sorted(int(r[0]) for r in rows(guesses_csv)) == list(range(N))


def test_restart_resumes_at_first_unanswered(guesses_csv: Path) -> None:
    srv, thread = start(guesses_csv)
    for index in (0, 1, 3):
        guess(srv, index, 1950)
    stop(srv, thread)
    srv, thread = start(guesses_csv)
    try:
        state = call(srv, "GET", "/api/state").json()
        assert (state["answered"], state["next"]) == (3, 2)
        assert call(srv, "POST", "/api/undo", {}).json()["undone"] == {"index": 3, "year": 1950}
    finally:
        stop(srv, thread)


# --- script ---------------------------------------------------------------------------


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("human_baseline_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_status_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = load_script()
    assert script.main(["--status", "--results-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "0 / 100 (not started)"
    assert list(tmp_path.iterdir()) == []  # --status creates nothing

    ids = [f"loc_{k}" for k in range(100)]
    write_sample(ids, paths.human_sample_path(tmp_path))
    store = GuessStore(paths.human_guesses_path(tmp_path), ids, 1860, 1999)
    store.record(0, 1900, 1.0)
    store.record(1, 1901, 1.0)
    assert script.main(["--status", "--results-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "2 / 100"


def test_script_rejects_bad_port() -> None:
    with pytest.raises(SystemExit):
        load_script().parse_args(["--port", "70000"])
