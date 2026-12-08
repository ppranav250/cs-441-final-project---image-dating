import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import photodate
from photodate.data.preview import (
    SheetLayout,
    caption_lines,
    contact_sheet,
    format_label,
    preview_path,
    sample_rows,
)


def test_layout_size_for_twenty_images() -> None:
    layout = SheetLayout()
    assert layout.tile == (1600 - 2 * 16 - 4 * 12) // 5 == 304
    rows = 4
    expected_h = 2 * 16 + rows * (304 + 56) + (rows - 1) * 12
    assert layout.size(20) == (1600, expected_h)
    assert layout.size(21)[1] > expected_h  # a fifth row
    assert layout.size(1) == layout.size(5)


def test_contact_sheet_dimensions_and_content(tmp_path: Path) -> None:
    items: list[tuple[Path, tuple[str, str]]] = []
    for k in range(20):
        size = (384, 256) if k % 2 else (256, 512)
        path = tmp_path / f"{k}.jpg"
        Image.new("RGB", size, (200, 30, 30)).save(path)
        items.append((path, (format_label(1900 + k, 1900 + k, 1900.0 + k), "loc")))
    items[3] = (tmp_path / "missing.jpg", ("1903", "loc"))  # must not crash
    sheet = contact_sheet(items)
    assert sheet.size == SheetLayout().size(20)
    pixels = np.asarray(sheet)
    first_tile = pixels[16 + 152, 16 + 152]  # centre of tile 0 holds the red image
    assert first_tile[0] > 150 and first_tile[1] < 80


def test_captions_are_ascii() -> None:
    # Pillow's default font has no glyphs beyond basic Latin punctuation.
    assert format_label(1920, 1925, 1922.5).isascii()


def test_long_captions_are_truncated(tmp_path: Path) -> None:
    path = tmp_path / "a.jpg"
    Image.new("RGB", (300, 300)).save(path)
    layout = SheetLayout(columns=2, width=400)
    sheet = contact_sheet([(path, ("x" * 500, "y" * 500))], layout)
    assert sheet.size == layout.size(1)


@pytest.mark.parametrize(
    ("ymin", "ymax", "year", "text"),
    [
        (1923, 1923, 1923.0, "1923"),
        (1920, 1925, 1922.5, "1922.5 (1920-1925)"),
        (1920, 1922, 1921.0, "1921 (1920-1922)"),
    ],
)
def test_format_label(ymin: int, ymax: int, year: float, text: str) -> None:
    assert format_label(ymin, ymax, year) == text


def test_caption_lines() -> None:
    row = pd.Series({"year_min": 1910, "year_max": 1915, "year": 1912.5, "source": "wikimedia"})
    assert caption_lines(row) == ("1912.5 (1910-1915)", "wikimedia")


def test_sample_rows_is_seeded_and_order_independent() -> None:
    frame = pd.DataFrame({"id": [f"p{k:03d}" for k in range(100)]})
    a = sample_rows(frame, 20, seed=3)["id"].tolist()
    b = sample_rows(frame.iloc[::-1], 20, seed=3)["id"].tolist()
    assert a == b and len(set(a)) == 20
    assert sample_rows(frame, 20, seed=4)["id"].tolist() != a
    assert len(sample_rows(frame.head(5), 20, seed=3)) == 5


def test_preview_path(tmp_path: Path) -> None:
    assert preview_path(20, tmp_path) == tmp_path / "previews" / "test_preview_20.jpg"


def test_preview_script(tmp_path: Path) -> None:
    images = tmp_path / "images" / "loc"
    images.mkdir(parents=True)
    rows = []
    for k in range(30):
        Image.new("RGB", (384, 256), (k * 8, 50, 50)).save(images / f"loc_{k}.jpg")
        rows.append(
            {
                "id": f"loc_{k}",
                "source": "loc",
                "year_min": 1900,
                "year_max": 1900 + k % 3,
                "year": 1900 + (k % 3) / 2,
                "split": "test" if k % 2 else "train",
            }
        )
    pd.DataFrame(rows).to_csv(tmp_path / "photos.csv", index=False)
    out = tmp_path / "sheet.jpg"
    script = Path(__file__).resolve().parents[1] / "scripts" / "05_preview_test.py"
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(photodate.__file__).parents[1]),
        "PHOTODATE_DATA_DIR": str(tmp_path),
    }
    cmd = [sys.executable, str(script), "--photos", str(tmp_path / "photos.csv"), "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False, env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == str(out)
    with Image.open(out) as sheet:
        assert sheet.size == SheetLayout().size(15)  # only 15 test photos exist
