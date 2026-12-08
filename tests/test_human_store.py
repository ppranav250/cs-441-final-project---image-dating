"""Tests for the human-baseline guess store and JPEG metadata stripping."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photodate.human.jpeg import strip_metadata
from photodate.human.store import GuessError, GuessStore

IDS = ["p0", "p1", "p2", "p3"]


def make_store(path: Path, ids: list[str] = IDS) -> GuessStore:
    return GuessStore(path, ids, 1860, 1999)


def jpeg_with_metadata(comment: bytes = b"Bronx, 1992", year: str = "1992") -> bytes:
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (64, 48, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x0132] = f"{year}:05:01 12:00:00"  # DateTime
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90, comment=comment, exif=exif.tobytes())
    return buffer.getvalue()


# --- store ----------------------------------------------------------------------------


def test_record_writes_csv_after_every_guess(tmp_path: Path) -> None:
    path = tmp_path / "hb" / "guesses.csv"
    store = make_store(path)
    assert not path.exists()
    progress = store.record(0, 1923, 4.567)
    assert (progress.answered, progress.total, progress.next_index) == (1, 4, 1)
    assert path.read_text(encoding="utf-8") == (
        "order,photo_id,guess_year,seconds\n0,p0,1923,4.57\n"
    )
    store.record(1, 1950, None)
    assert path.read_text(encoding="utf-8").splitlines()[-1] == "1,p1,1950,"
    assert [p.name for p in path.parent.iterdir()] == ["guesses.csv"]  # no temp files left


def test_overwrite_and_undo_follow_answer_order(tmp_path: Path) -> None:
    store = make_store(tmp_path / "guesses.csv")
    store.record(0, 1900, 1.0)
    store.record(1, 1910, 1.0)
    store.record(0, 1905, 2.0)  # re-answer: replaces, becomes the most recent
    assert [(g.order, g.guess_year) for g in store.guesses()] == [(1, 1910), (0, 1905)]
    undone, progress = store.undo()
    assert undone is not None
    assert (undone.order, undone.guess_year) == (0, 1905)
    assert (progress.answered, progress.next_index) == (1, 0)


def test_undo_with_nothing_to_undo(tmp_path: Path) -> None:
    undone, progress = make_store(tmp_path / "guesses.csv").undo()
    assert undone is None
    assert progress.answered == 0


def test_restart_resumes_and_undo_still_removes_the_latest(tmp_path: Path) -> None:
    path = tmp_path / "guesses.csv"
    store = make_store(path)
    for index, year in [(0, 1900), (2, 1950), (1, 1930)]:
        store.record(index, year, 3.0)
    reopened = make_store(path)
    assert reopened.progress().next_index == 3
    undone, progress = reopened.undo()
    assert undone is not None and undone.order == 1
    assert progress.next_index == 1
    assert make_store(path).progress().answered == 2


@pytest.mark.parametrize(
    ("index", "year"),
    [(-1, 1900), (4, 1900), ("1", 1900), (1.0, 1900), (True, 1900), (None, 1900)],
)
def test_bad_index_is_rejected(tmp_path: Path, index: object, year: object) -> None:
    with pytest.raises(GuessError, match="index"):
        make_store(tmp_path / "guesses.csv").record(index, year, 1.0)


@pytest.mark.parametrize("year", [1859, 2000, "1900", 1900.0, False, None])
def test_bad_year_is_rejected_without_writing(tmp_path: Path, year: object) -> None:
    path = tmp_path / "guesses.csv"
    with pytest.raises(GuessError, match=r"year must be an integer in 1860\.\.1999"):
        make_store(path).record(0, year, 1.0)
    assert not path.exists()


def test_bounds_are_inclusive(tmp_path: Path) -> None:
    store = make_store(tmp_path / "guesses.csv")
    store.record(0, 1860, 1.0)
    store.record(1, 1999, 1.0)
    assert store.progress().answered == 2


@pytest.mark.parametrize(
    "text",
    [
        "order,photo_id,year,seconds\n",  # wrong columns
        "order,photo_id,guess_year,seconds\n0,p1,1900,1.0\n",  # different sample
        "order,photo_id,guess_year,seconds\n9,p0,1900,1.0\n",  # index out of range
        "order,photo_id,guess_year,seconds\n0,p0,2050,1.0\n",  # year out of range
        "order,photo_id,guess_year,seconds\n0,p0,1900,x\n",  # bad seconds
        "order,photo_id,guess_year,seconds\n0,p0,1900,1\n0,p0,1901,1\n",  # repeated
    ],
)
def test_unusable_guesses_file_fails_loudly(tmp_path: Path, text: str) -> None:
    path = tmp_path / "guesses.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(GuessError):
        make_store(path)


# --- JPEG metadata --------------------------------------------------------------------


def test_strip_metadata_removes_comments_and_exif_losslessly() -> None:
    original = jpeg_with_metadata()
    assert b"Bronx, 1992" in original
    assert b"1992:05:01" in original
    stripped = strip_metadata(original)
    assert b"Bronx" not in stripped
    assert b"1992:05:01" not in stripped
    assert b"Exif" not in stripped
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(stripped)) as b:
        assert "comment" not in b.info
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_strip_metadata_keeps_clean_files_intact() -> None:
    rng = np.random.default_rng(1)
    buffer = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(buffer, "JPEG")
    clean = buffer.getvalue()
    assert strip_metadata(clean) == clean


@pytest.mark.parametrize(
    "data", [b"", b"GIF89a", b"\xff\xd8\xff\xfe\x00\x40abc", b"\xff\xd8\xff\xe0\x00\x01"]
)
def test_strip_metadata_rejects_malformed_input(data: bytes) -> None:
    with pytest.raises(ValueError, match="JPEG"):
        strip_metadata(data)
