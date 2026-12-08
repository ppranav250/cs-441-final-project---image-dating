import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photodate.config import ImageConfig
from photodate.data.images import ImageRejectedError, process_and_save

CFG = ImageConfig(short_side=256, min_source_short_side=256, jpeg_quality=92, max_aspect_ratio=4.0)


def _encode(img: Image.Image, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_resizes_short_side_and_keeps_aspect(tmp_path: Path) -> None:
    raw = _encode(Image.new("RGB", (1200, 800), (120, 80, 40)))
    saved = process_and_save(raw, tmp_path / "a.jpg", CFG)
    assert (saved.width, saved.height) == (384, 256)
    assert (saved.source_width, saved.source_height) == (1200, 800)
    assert len(saved.sha256) == 64
    with Image.open(saved.path) as out:
        assert out.mode == "RGB"
        assert out.size == (384, 256)


def test_portrait_orientation(tmp_path: Path) -> None:
    raw = _encode(Image.new("RGB", (600, 900)))
    saved = process_and_save(raw, tmp_path / "p.jpg", CFG)
    assert (saved.width, saved.height) == (256, 384)


def test_sixteen_bit_greyscale_tiff_is_normalised(tmp_path: Path) -> None:
    arr = np.linspace(0, 65535, 512 * 512, dtype=np.uint16).reshape(512, 512)
    raw = _encode(Image.fromarray(arr), fmt="TIFF")
    saved = process_and_save(raw, tmp_path / "t.jpg", CFG)
    with Image.open(saved.path) as out:
        pixels = np.asarray(out)
    assert pixels.min() < 20 and pixels.max() > 235  # full dynamic range kept


def test_rgba_composited_on_white(tmp_path: Path) -> None:
    raw = _encode(Image.new("RGBA", (300, 300), (0, 0, 0, 0)), fmt="PNG")
    saved = process_and_save(raw, tmp_path / "rgba.jpg", CFG)
    with Image.open(saved.path) as out:
        assert np.asarray(out).mean() > 250


@pytest.mark.parametrize(
    ("size", "reason"),
    [((200, 900), "too_small"), ((2000, 300), "extreme_aspect")],
)
def test_rejections(tmp_path: Path, size: tuple[int, int], reason: str) -> None:
    with pytest.raises(ImageRejectedError) as exc:
        process_and_save(_encode(Image.new("RGB", size)), tmp_path / "x.jpg", CFG)
    assert exc.value.reason == reason
    assert not (tmp_path / "x.jpg").exists()


def test_garbage_bytes_rejected(tmp_path: Path) -> None:
    with pytest.raises(ImageRejectedError) as exc:
        process_and_save(b"<html>not an image</html>", tmp_path / "g.jpg", CFG)
    assert exc.value.reason == "undecodable"


def test_source_jpeg_comment_is_not_copied(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (400, 300), (120, 80, 40)).save(buffer, "JPEG", comment=b"Caption, 1888")
    dest = tmp_path / "out.jpg"
    process_and_save(buffer.getvalue(), dest, CFG)
    data = dest.read_bytes()
    assert b"1888" not in data and b"\xff\xfe" not in data.split(b"\xff\xda")[0]
