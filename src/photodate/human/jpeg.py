"""Lossless removal of embedded text from JPEG files.

Some processed images still carry the source file's JPEG comment (COM
segment), e.g. a catalogue caption with a place and year. Browsers never show
it, but the human baseline must not hand out anything beyond pixels, so
served bytes drop every COM and APPn segment except those needed to decode
the image correctly: APP0 (JFIF), APP2 (ICC colour profile) and APP14 (Adobe
colour transform). Entropy-coded data is copied untouched, so pixels are
identical.
"""

from __future__ import annotations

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
