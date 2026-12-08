from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from photodate.data.jpeg import strip_file


def _jpeg(comment: bytes | None) -> bytes:
    rng = np.random.default_rng(0)
    buffer = io.BytesIO()
    extra = {"comment": comment} if comment else {}
    Image.fromarray(rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)).save(buffer, "JPEG", **extra)
    return buffer.getvalue()


def test_strip_file_removes_comment_and_keeps_pixels(tmp_path: Path) -> None:
    path = tmp_path / "a.jpg"
    path.write_bytes(_jpeg(b"Shot in 1912"))
    before = np.asarray(Image.open(path).convert("RGB"))
    changed, sha = strip_file(path)
    data = path.read_bytes()
    assert changed and b"1912" not in data
    assert sha == hashlib.sha256(data).hexdigest()
    assert np.array_equal(np.asarray(Image.open(path).convert("RGB")), before)
    assert strip_file(path) == (False, sha)  # idempotent


def test_clean_file_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "b.jpg"
    path.write_bytes(_jpeg(None))
    mtime = path.stat().st_mtime_ns
    changed, _ = strip_file(path)
    assert not changed and path.stat().st_mtime_ns == mtime
