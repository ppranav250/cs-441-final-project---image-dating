import csv
from pathlib import Path

import pytest

from photodate.data.schema import PhotoRecord, RecordWriter, make_photo_id


def _record(photo_id: str) -> PhotoRecord:
    return PhotoRecord(
        id=photo_id,
        source="loc",
        collection="fsa-owi",
        title="Farm family",
        date_string="1936",
        year_min=1936,
        year_max=1936,
        year=1936.0,
        decade=1930,
        page_url="https://www.loc.gov/item/x/",
        image_url="https://tile.loc.gov/x.jpg",
        rights="No known restrictions on publication.",
        width=384,
        height=256,
        source_width=3000,
        source_height=2000,
        sha256="0" * 64,
        downloaded_at=PhotoRecord.now(),
    )


def test_make_photo_id_is_filesystem_safe() -> None:
    assert make_photo_id("wikimedia", "12345") == "wikimedia_12345"
    assert "/" not in make_photo_id("loc", "a/b c")
    with pytest.raises(ValueError, match="empty"):
        make_photo_id("loc", "///")


def test_writer_is_resumable_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "loc.csv"
    with RecordWriter(path) as writer:
        writer.write(_record("loc_1"))
        writer.write(_record("loc_1"))  # duplicate ignored
    with RecordWriter(path) as writer:
        assert writer.existing_ids == {"loc_1"}
        writer.write(_record("loc_2"))
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["id"] for r in rows] == ["loc_1", "loc_2"]
    assert tuple(rows[0]) == PhotoRecord.COLUMNS


def test_writer_refuses_mismatched_header(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("id,year\nx,1900\n")
    with pytest.raises(ValueError, match="refusing to append"):
        RecordWriter(path)
