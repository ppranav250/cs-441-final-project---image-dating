"""Lossless removal of embedded text from JPEG files.

Images saved before ``photodate.data.images`` stopped copying source
comments can carry the source file's JPEG comment (COM segment), e.g. a
catalogue caption with a place and year. ``strip_metadata`` drops every COM and
APPn segment except those needed to decode the image correctly: APP0 (JFIF),
APP2 (ICC colour profile) and APP14 (Adobe colour transform). Entropy-coded
data is copied untouched, so pixels are identical. The human baseline strips
served bytes with it, and ``strip_file`` cleans a saved image in place.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

_SOI = b"\xff\xd8"
_SOS = 0xDA
_COM = 0xFE
_APP0, _APP15 = 0xE0, 0xEF
_KEEP_APP = frozenset({0xE0, 0xE2, 0xEE})
# Markers without a length field: TEM and RST0-7.
_STANDALONE = frozenset({0x01, *range(0xD0, 0xD8)})


def strip_metadata(data: bytes) -> bytes:
    """``data`` without COM and non-essential APPn segments before the first scan.

    Raises ``ValueError`` if ``data`` is not a well-formed JPEG header.
    """
    if not data.startswith(_SOI):
        raise ValueError("not a JPEG (missing SOI marker)")
    out = bytearray(_SOI)
    pos = len(_SOI)
    while True:
        if pos + 2 > len(data) or data[pos] != 0xFF:
            raise ValueError(f"malformed JPEG: expected a marker at byte {pos}")
        while pos + 1 < len(data) and data[pos + 1] == 0xFF:  # optional fill bytes
            pos += 1
        marker = data[pos + 1]
        if marker == _SOS:  # image data follows: copy the rest verbatim
            out += data[pos:]
            return bytes(out)
        if marker in _STANDALONE:
            out += data[pos : pos + 2]
            pos += 2
            continue
        if pos + 4 > len(data):
            raise ValueError("malformed JPEG: truncated segment header")
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")  # includes itself
        end = pos + 2 + length
        if length < 2 or end > len(data):
            raise ValueError(f"malformed JPEG: bad segment length at byte {pos}")
        drop = marker == _COM or (_APP0 <= marker <= _APP15 and marker not in _KEEP_APP)
        if not drop:
            out += data[pos:end]
        pos = end


def _pixels(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"))


def strip_file(path: Path) -> tuple[bool, str]:
    """Strip ``path`` in place (atomically); return ``(changed, sha256 of the file)``.

    Raises ``ValueError`` if the stripped image would decode to different pixels.
    """
    data = path.read_bytes()
    clean = strip_metadata(data)
    if clean == data:
        return False, hashlib.sha256(data).hexdigest()
    if not np.array_equal(_pixels(clean), _pixels(data)):
        raise ValueError(f"stripping {path} would change its pixels")
    tmp = path.with_name(f".{path.name}.strip.tmp")
    tmp.write_bytes(clean)
    tmp.replace(path)
    return True, hashlib.sha256(clean).hexdigest()
