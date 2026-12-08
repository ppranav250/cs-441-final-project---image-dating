"""Contact sheets: a captioned grid of photos for eyeballing a split."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from photodate import paths

PREVIEW_DIR_NAME = "previews"


@dataclass(frozen=True, slots=True)
class SheetLayout:
    """Grid geometry in pixels. The defaults give a 1600 px wide, 5-column sheet."""

    columns: int = 5
    width: int = 1600
    margin: int = 16
    gap: int = 12
    caption_height: int = 56
    font_size: int = 20
    background: tuple[int, int, int] = (245, 245, 245)
    tile_background: tuple[int, int, int] = (225, 225, 225)
    text_colour: tuple[int, int, int] = (20, 20, 20)

    @property
    def tile(self) -> int:
        """Side of the square image box in each cell."""
        usable = self.width - 2 * self.margin - (self.columns - 1) * self.gap
        if usable < self.columns:
            raise ValueError("layout too narrow for the requested number of columns")
        return usable // self.columns

    def size(self, n_images: int) -> tuple[int, int]:
        """``(width, height)`` of a sheet holding ``n_images``."""
        rows = max(1, math.ceil(n_images / self.columns))
        cell_h = self.tile + self.caption_height
        return self.width, 2 * self.margin + rows * cell_h + (rows - 1) * self.gap


def format_label(year_min: int, year_max: int, year: float) -> str:
    """``"1923"`` for an exact year, ``"1922.5 (1920-1925)"`` for a range.

    The range separator is an ASCII hyphen: Pillow's default font has no en dash.

    >>> format_label(1923, 1923, 1923.0)
    '1923'
    >>> format_label(1920, 1925, 1922.5)
    '1922.5 (1920-1925)'
    """
    if year_min == year_max:
        return str(year_min)
    return f"{year:g} ({year_min}-{year_max})"


def caption_lines(row: pd.Series) -> tuple[str, str]:
    label = format_label(int(row["year_min"]), int(row["year_max"]), float(row["year"]))
    return label, str(row["source"])


def sample_rows(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """``n`` rows drawn reproducibly (independent of input row order)."""
    ordered = frame.sort_values("id", kind="stable")
    return ordered.sample(n=min(n, len(ordered)), random_state=np.random.default_rng(seed))


def _fit_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int
) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def contact_sheet(
    items: Sequence[tuple[Path, Sequence[str]]], layout: SheetLayout | None = None
) -> Image.Image:
    """Grid of images (fit inside square tiles) with caption lines under each.

    ``items`` are ``(image_path, caption_lines)``; a missing or unreadable image
    is drawn as an empty tile with a note instead of aborting the sheet.
    """
    layout = layout or SheetLayout()
    sheet = Image.new("RGB", layout.size(len(items)), layout.background)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=layout.font_size)
    if not isinstance(font, ImageFont.FreeTypeFont):  # Pillow without FreeType
        raise RuntimeError("Pillow was built without FreeType; cannot render captions")
    tile = layout.tile
    line_h = layout.caption_height // 2
    for k, (path, lines) in enumerate(items):
        row, col = divmod(k, layout.columns)
        x = layout.margin + col * (tile + layout.gap)
        y = layout.margin + row * (tile + layout.caption_height + layout.gap)
        draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill=layout.tile_background)
        try:
            with Image.open(path) as img:
                thumb = ImageOps.contain(img.convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x + (tile - thumb.width) // 2, y + (tile - thumb.height) // 2))
        except (OSError, ValueError):
            draw.text((x + 8, y + 8), "image unavailable", fill=layout.text_colour, font=font)
        for i, text in enumerate(lines[:2]):
            draw.text(
                (x, y + tile + 4 + i * line_h),
                _fit_text(draw, text, font, tile),
                fill=layout.text_colour,
                font=font,
            )
    return sheet


def preview_path(n: int, data_dir: Path | None = None) -> Path:
    """``data/previews/test_preview_<n>.jpg`` (git-ignored: images are not redistributed)."""
    return (data_dir or paths.DATA_DIR) / PREVIEW_DIR_NAME / f"test_preview_{n}.jpg"
