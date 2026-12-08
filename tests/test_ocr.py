"""Year matching, candidate filtering and review sheets (offline; Vision only on macOS)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from photodate.config import OcrConfig, load_analysis_config
from photodate.eval.ocr import (
    ReviewItem,
    TextHit,
    YearCandidate,
    find_years,
    merge_scales,
    recognize,
    review_sheet,
    upscale,
    vision_to_top_left,
    year_candidates,
)

CFG = OcrConfig(
    min_year=1850, max_year=2005, upscales=(1, 2, 4), min_confidence=0.3, match_tolerance_years=2
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1923", [1923]),
        ("Sept. 12, 1953", [1953]),
        ("1890-1895", [1890, 1895]),
        ("c1910.", [1910]),
        ("(1888)", [1888]),
        ("'53", []),
        ("LC-USZ62-19234", []),
        ("Neg. 123456", []),
        ("19234 1923", [1923]),
        ("1849 1850 2005 2006", [1850, 2005]),
        ("No. 2417", []),
        ("1923 and again 1923", [1923]),
        ("", []),
    ],
)
def test_find_years(text: str, expected: list[int]) -> None:
    assert find_years(text, 1850, 2005) == expected


def test_vision_box_flips_to_top_left() -> None:
    assert vision_to_top_left(0.2, 0.1, 0.3, 0.2) == pytest.approx((0.2, 0.7, 0.3, 0.2))
    # Boxes poking out of the image are clipped to it.
    assert vision_to_top_left(-0.1, 0.9, 0.5, 0.2) == pytest.approx((0.0, 0.0, 0.4, 0.1))


def test_year_candidates_filters_confidence_and_range() -> None:
    hits = [
        TextHit("Copyright 1904", 0.9, (0.0, 0.0, 0.1, 0.1)),
        TextHit("1911", 0.2, (0.0, 0.0, 0.1, 0.1)),  # below min_confidence
        TextHit("1890-1895", 0.3, (0.5, 0.5, 0.1, 0.1)),  # at the threshold: kept
        TextHit("No. 3046", 0.99, (0.0, 0.0, 0.1, 0.1)),  # out of range
    ]
    found = year_candidates(hits, CFG)
    assert [(c.hit.text, c.year) for c in found] == [
        ("Copyright 1904", 1904),
        ("1890-1895", 1890),
        ("1890-1895", 1895),
    ]


def _cand(text: str, year: int, x: float = 0.0) -> YearCandidate:
    return YearCandidate(TextHit(text, 1.0, (x, 0.0, 0.1, 0.1)), year)


def test_merge_scales_unions_and_keeps_smallest_factor() -> None:
    merged = merge_scales(
        {
            4: [_cand("July, 1889.", 1889, x=0.4), _cand("1906", 1906)],
            1: [_cand("July, 1889", 1889, x=0.1)],
            2: [_cand("IL I3 FEB 1920", 1920), _cand("july 1889", 1889, x=0.2)],
        }
    )
    assert [(s.candidate.hit.text, s.candidate.year, s.upscale) for s in merged] == [
        ("July, 1889", 1889, 1),  # also read at x2 and x4: kept once, from x1
        ("IL I3 FEB 1920", 1920, 2),
        ("1906", 1906, 4),
    ]
    assert merged[0].candidate.hit.bbox[0] == 0.1


def test_merge_scales_keeps_same_year_in_different_text() -> None:
    merged = merge_scales({1: [_cand("1923", 1923)], 2: [_cand("June 1923", 1923)]})
    assert [s.upscale for s in merged] == [1, 2]
    assert merge_scales({1: [], 2: []}) == []


@pytest.mark.parametrize("upscales", [(), (0, 2), (2, 2)])
def test_ocr_config_rejects_bad_upscales(upscales: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="upscales"):
        OcrConfig(
            min_year=1850,
            max_year=2005,
            upscales=upscales,
            min_confidence=0.3,
            match_tolerance_years=2,
        )


def test_repo_config_unions_three_scales() -> None:
    assert load_analysis_config().ocr.upscales == (1, 2, 4)


def test_upscale_uses_factor_and_rgb() -> None:
    small = Image.new("L", (10, 7))
    big = upscale(small, 4)
    assert big.size == (40, 28)
    assert big.mode == "RGB"
    assert upscale(small, 1).size == (10, 7)


def test_review_sheet_grid(tmp_path: Path) -> None:
    items = []
    for k, size in enumerate([(256, 320), (300, 256), (256, 256)]):
        path = tmp_path / f"{k}.jpg"
        Image.new("RGB", size, (200, 200, 200)).save(path)
        caption = [f"photo_{k}", "label 1923 | [1923]", "1. " + "long recognised text " * 10]
        items.append(ReviewItem(path=path, caption=caption, boxes=[(0.1, 0.8, 0.5, 0.1)]))
    sheet = review_sheet(items)
    # Three of the default four columns are used, each as wide as the widest photo;
    # the long caption wraps below the tallest photo instead of widening the cell.
    assert sheet.width == 2 * 16 + 3 * 300 + 2 * 16
    assert sheet.height > 320 + 4 * 14
    # The hit box is outlined in the box colour on the first photo (left edge, mid-height).
    assert sheet.getpixel((16 + 25, 16 + int(0.85 * 320))) == (230, 0, 0)


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision is macOS-only")
def test_recognize_reads_a_printed_year(tmp_path: Path) -> None:
    image = Image.new("RGB", (256, 128), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 40), "June 1923", fill="black", font=ImageFont.load_default(size=36))
    path = tmp_path / "caption.png"
    image.save(path)
    hits = recognize(path, upscale_factor=2)
    assert 1923 in [c.year for c in year_candidates(hits, CFG)]
    x, y, w, h = next(hit.bbox for hit in hits if "1923" in hit.text)
    assert 0 <= x < 0.2 and 0.2 < y < 0.5 and w > 0.3 and 0 < h < 0.5
