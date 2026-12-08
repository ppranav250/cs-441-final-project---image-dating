"""Decode, validate, resize and atomically save downloaded photographs."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

from photodate.config import ImageConfig

# Archive scans can be very large but legitimate; still cap decompression to
# guard against malformed or malicious files.
Image.MAX_IMAGE_PIXELS = 250_000_000


class ImageRejectedError(ValueError):
    """The bytes are not a usable photograph under the configured rules."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class SavedImage:
    path: Path
    width: int
    height: int
    sha256: str
    source_width: int
    source_height: int


def _to_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL mode (incl. 16-bit greyscale TIFFs) to 8-bit RGB."""
    if img.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = np.percentile(arr, [0.5, 99.5])
        scaled = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        img = Image.fromarray(scaled.astype(np.uint8), mode="L")
    if img.mode in {"RGBA", "LA", "PA"} or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert("RGB")


def process_image(raw: bytes, cfg: ImageConfig) -> tuple[Image.Image, tuple[int, int]]:
    """Decode and resize so the short side equals ``cfg.short_side``.

    Returns the processed image and the original (width, height).
    Raises ``ImageRejectedError`` for undecodable, too-small or extreme-aspect inputs.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img: Image.Image = Image.open(io.BytesIO(raw))
            source_size = img.size
            # JPEG draft mode decodes at a reduced scale: much faster for big scans.
            if isinstance(img, ImageFile.ImageFile) and img.format == "JPEG":
                scale = min(img.size) / cfg.short_side
                if scale >= 2:
                    img.draft("RGB", (img.size[0] // int(scale), img.size[1] // int(scale)))
            img = ImageOps.exif_transpose(img)
            img.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageRejectedError("undecodable", str(exc)) from exc
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageRejectedError("decompression_bomb", str(exc)) from exc

    width, height = img.size
    short, long_ = min(width, height), max(width, height)
    if min(source_size) < cfg.min_source_short_side:
        raise ImageRejectedError("too_small", f"{source_size}")
    if long_ / short > cfg.max_aspect_ratio:
        raise ImageRejectedError("extreme_aspect", f"{width}x{height}")

    img = _to_rgb(img)
    ratio = cfg.short_side / short
    new_size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    if new_size != img.size:
        img = img.resize(new_size, Image.Resampling.LANCZOS, reducing_gap=3.0)
    return img, source_size


def save_jpeg_atomic(img: Image.Image, dest: Path, quality: int) -> str:
    """Write ``img`` as JPEG via a temp file + rename; return sha256 of the bytes."""
    buffer = io.BytesIO()
    # comment=b"": Pillow otherwise copies the source JPEG comment (often a
    # caption with a date) into the output; saved images carry pixels only.
    img.save(buffer, format="JPEG", quality=quality, optimize=True, progressive=True, comment=b"")
    data = buffer.getvalue()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp-", suffix=".jpg")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        Path(tmp).replace(dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return hashlib.sha256(data).hexdigest()


def process_and_save(raw: bytes, dest: Path, cfg: ImageConfig) -> SavedImage:
    img, (src_w, src_h) = process_image(raw, cfg)
    digest = save_jpeg_atomic(img, dest, cfg.jpeg_quality)
    return SavedImage(dest, img.width, img.height, digest, src_w, src_h)
