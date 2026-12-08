"""Find years written in test photos (mount captions, signs, handwritten dates).

Text is read with Apple Vision's ``VNRecognizeTextRequest`` (accurate level,
language correction off so digits are not "corrected" into words). Vision is
macOS-only: ``recognize`` imports it lazily, so everything else here, including
the year matching and the contact sheets, runs on any platform.

Bounding boxes are normalised to the image size with the origin at the
**top-left** corner (Vision reports bottom-left; ``recognize`` converts).
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from photodate.config import OcrConfig

# Four digits not touching another digit: "LC-USZ62-19234" holds no year.
_YEAR = re.compile(r"(?<!\d)\d{4}(?!\d)")

BBox = tuple[float, float, float, float]  # x, y, w, h; normalised, top-left origin


@dataclass(frozen=True, slots=True)
class TextHit:
    """One line of text Vision recognised."""

    text: str
    confidence: float
    bbox: BBox


@dataclass(frozen=True, slots=True)
class YearCandidate:
    """A year-like number inside a recognised line of text."""

    hit: TextHit
    year: int


def find_years(text: str, min_year: int, max_year: int) -> list[int]:
    """Four-digit numbers in ``[min_year, max_year]`` that are not part of a longer digit run.

    Each year is returned once, in order of first appearance.

    >>> find_years("Sept. 12, 1953", 1850, 2005)
    [1953]
    >>> find_years("1890-1895", 1850, 2005)
    [1890, 1895]
    >>> find_years("LC-USZ62-19234", 1850, 2005)
    []
    >>> find_years("No. 2417, 1923 and 1923", 1850, 2005)
    [1923]
    """
    years: list[int] = []
    for match in _YEAR.finditer(text):
        year = int(match.group())
        if min_year <= year <= max_year and year not in years:
            years.append(year)
    return years


def vision_to_top_left(x: float, y: float, w: float, h: float) -> BBox:
    """Convert a Vision box (bottom-left origin) to a top-left-origin box inside the image.

    Vision can place a box slightly outside the image; it is clipped to ``[0, 1]``.

    >>> vision_to_top_left(0.1, 0.0, 0.5, 0.25)
    (0.1, 0.75, 0.5, 0.25)
    >>> vision_to_top_left(-0.25, 0.5, 0.75, 0.75)
    (0.0, 0.0, 0.5, 0.5)
    """
    left, right = max(0.0, x), min(1.0, x + w)
    top, bottom = max(0.0, 1.0 - y - h), min(1.0, 1.0 - y)
    return (left, top, right - left, bottom - top)


def upscale(image: Image.Image, factor: int) -> Image.Image:
    """``image`` in RGB, enlarged ``factor`` times with Lanczos resampling."""
    image = image.convert("RGB")
    if factor == 1:
        return image
    size = (image.width * factor, image.height * factor)
    return image.resize(size, Image.Resampling.LANCZOS)


def recognize(path: Path, upscale_factor: int) -> list[TextHit]:
    """Recognise text in the image at ``path`` with Apple Vision (macOS only).

    The image is upscaled first: the 256 px copies hold captions only a few
    pixels tall. Recognition level is accurate and language correction is off.
    """
    import objc  # noqa: PLC0415 - macOS-only; keeps the module importable elsewhere
    import Vision  # noqa: PLC0415

    with Image.open(path) as img:
        big = upscale(img, upscale_factor)
    buffer = io.BytesIO()
    big.save(buffer, format="PNG")

    hits: list[TextHit] = []
    with objc.autorelease_pool():
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
            buffer.getvalue(), None
        )
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Vision text recognition failed on {path.name}: {error}")
        for observation in request.results() or []:
            candidates = observation.topCandidates_(1)
            if not candidates:
                continue
            best = candidates[0]
            box = observation.boundingBox()
            hits.append(
                TextHit(
                    text=str(best.string()),
                    confidence=float(best.confidence()),
                    bbox=vision_to_top_left(
                        float(box.origin.x),
                        float(box.origin.y),
                        float(box.size.width),
                        float(box.size.height),
                    ),
                )
            )
    return hits


def year_candidates(hits: Sequence[TextHit], cfg: OcrConfig) -> list[YearCandidate]:
    """Every in-range year in hits at or above ``cfg.min_confidence``."""
    return [
        YearCandidate(hit=hit, year=year)
        for hit in hits
        if hit.confidence >= cfg.min_confidence
        for year in find_years(hit.text, cfg.min_year, cfg.max_year)
    ]


@dataclass(frozen=True, slots=True)
class ScaledCandidate:
    """A year candidate and the upscale factor whose recognition produced it."""

    candidate: YearCandidate
    upscale: int


def normalise_text(text: str) -> str:
    """Case-folded letters and digits only, so trivially different readings compare equal.

    >>> normalise_text("Soutwest of Third and James, July 1889.")
    'soutwestofthirdandjamesjuly1889'
    >>> normalise_text("IL. 13 FEB 1920") == normalise_text("il 13 Feb  1920")
    True
    """
    return "".join(char for char in text.casefold() if char.isalnum())


def merge_scales(by_scale: dict[int, Sequence[YearCandidate]]) -> list[ScaledCandidate]:
    """Union of one photo's candidates over upscale factors.

    Candidates with the same year and normalised text are one reading; it is
    kept from the smallest factor that found it. Output is ordered by factor,
    then by reading order within a factor.
    """
    seen: set[tuple[int, str]] = set()
    merged: list[ScaledCandidate] = []
    for factor in sorted(by_scale):
        for cand in by_scale[factor]:
            key = (cand.year, normalise_text(cand.hit.text))
            if key not in seen:
                seen.add(key)
                merged.append(ScaledCandidate(candidate=cand, upscale=factor))
    return merged


def scan(path: Path, cfg: OcrConfig) -> list[ScaledCandidate]:
    """Year candidates in one image, unioned over ``cfg.upscales`` (macOS only)."""
    return merge_scales(
        {factor: year_candidates(recognize(path, factor), cfg) for factor in cfg.upscales}
    )


# ---------------------------------------------------------------------------
# Contact sheets for checking each reading by eye
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReviewItem:
    """One photo on a review sheet: its image, caption lines and boxes to outline."""

    path: Path
    caption: Sequence[str]
    boxes: Sequence[BBox]


@dataclass(frozen=True, slots=True)
class ReviewLayout:
    columns: int = 4
    margin: int = 16
    gap: int = 16
    font_size: int = 14
    line_gap: int = 3
    box_width: int = 2
    background: tuple[int, int, int] = (245, 245, 245)
    text_colour: tuple[int, int, int] = (20, 20, 20)
    box_colour: tuple[int, int, int] = (230, 0, 0)


def _wrap(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int
) -> list[str]:
    """Greedy character wrap so long recognised text never overflows its cell."""
    lines: list[str] = []
    current = ""
    for char in text:
        if current and draw.textlength(current + char, font=font) > width:
            lines.append(current)
            current = ""
        current += char
    if current or not lines:
        lines.append(current)
    return lines


def _printable(text: str) -> str:
    """Escape non-ASCII: Pillow's built-in font has no accented or non-Latin glyphs.

    >>> print(_printable("MI-CARÈME 1906"))
    MI-CAR\\xc8ME 1906
    """
    return text.encode("ascii", "backslashreplace").decode("ascii")


def review_sheet(items: Sequence[ReviewItem], layout: ReviewLayout | None = None) -> Image.Image:
    """Photos at native size, numbered hit boxes outlined, caption lines below each.

    Box ``k`` on a photo is labelled ``k`` so it can be matched to caption line ``k``.
    Non-ASCII caption characters are shown as escapes (e.g. ``\\xc8``).
    """
    layout = layout or ReviewLayout()
    font = ImageFont.load_default(size=layout.font_size)
    if not isinstance(font, ImageFont.FreeTypeFont):  # Pillow without FreeType
        raise RuntimeError("Pillow was built without FreeType; cannot render captions")
    images: list[Image.Image] = []
    for item in items:
        with Image.open(item.path) as opened:
            images.append(opened.convert("RGB"))
    cell_w = max(img.width for img in images)
    cell_img_h = max(img.height for img in images)
    line_h = layout.font_size + layout.line_gap
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    wrapped = [
        [line for text in item.caption for line in _wrap(measure, _printable(text), font, cell_w)]
        for item in items
    ]
    caption_h = max(len(lines) for lines in wrapped) * line_h + layout.line_gap
    rows = max(1, math.ceil(len(items) / layout.columns))
    columns = min(layout.columns, len(items))
    cell_h = cell_img_h + caption_h
    sheet = Image.new(
        "RGB",
        (
            2 * layout.margin + columns * cell_w + (columns - 1) * layout.gap,
            2 * layout.margin + rows * cell_h + (rows - 1) * layout.gap,
        ),
        layout.background,
    )
    draw = ImageDraw.Draw(sheet)
    for k, (item, img, lines) in enumerate(zip(items, images, wrapped, strict=True)):
        row, col = divmod(k, layout.columns)
        x0 = layout.margin + col * (cell_w + layout.gap)
        y0 = layout.margin + row * (cell_h + layout.gap)
        sheet.paste(img, (x0, y0))
        for n, (bx, by, bw, bh) in enumerate(item.boxes, start=1):
            left, top = x0 + bx * img.width, y0 + by * img.height
            right, bottom = left + bw * img.width, top + bh * img.height
            draw.rectangle(
                (left - 1, top - 1, right + 1, bottom + 1),
                outline=layout.box_colour,
                width=layout.box_width,
            )
            draw.text((left, max(y0, top - line_h)), str(n), fill=layout.box_colour, font=font)
        for i, line in enumerate(lines):
            draw.text(
                (x0, y0 + cell_img_h + layout.line_gap + i * line_h),
                line,
                fill=layout.text_colour,
                font=font,
            )
    return sheet
