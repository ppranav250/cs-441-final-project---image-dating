"""The metadata contract shared by every data source.

Each source adapter appends ``PhotoRecord`` rows to its own CSV under
``metadata/sources/<source>.csv``. Downstream steps (dedup, split, training)
read only these columns, so adding a source never requires changing them.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from photodate.paths import METADATA_DIR

SOURCES_DIR = METADATA_DIR / "sources"

_ID_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def make_photo_id(source: str, native_id: str) -> str:
    """Stable, filesystem-safe id: ``<source>_<native id>``.

    >>> make_photo_id("loc", "2017762891")
    'loc_2017762891'
    >>> make_photo_id("wikimedia", "File:Foo bar (1920).jpg")
    'wikimedia_File_Foo_bar_1920_.jpg'
    """
    safe = _ID_SAFE.sub("_", native_id.strip()).strip("_")
    if not safe:
        raise ValueError(f"native id {native_id!r} is empty after sanitising")
    return f"{source}_{safe}"[:200]


@dataclass(frozen=True, slots=True)
class PhotoRecord:
    """One labelled, downloaded photograph."""

    id: str
    source: str  # "loc" | "wikimedia"
    collection: str  # LoC collection / Commons category the item came from
    title: str
    date_string: str  # the raw date text exactly as catalogued
    year_min: int
    year_max: int
    year: float  # label: midpoint of [year_min, year_max]
    decade: int
    page_url: str  # human-readable item page
    image_url: str  # the exact file URL that was downloaded
    rights: str  # rights statement / licence as published by the source
    width: int  # saved image size after resizing
    height: int
    source_width: int  # size of the file as downloaded, before resizing
    source_height: int
    sha256: str  # of the saved JPEG bytes
    downloaded_at: str  # ISO-8601 UTC

    COLUMNS: ClassVar[tuple[str, ...]]

    @staticmethod
    def now() -> str:
        return datetime.now(UTC).isoformat(timespec="seconds")


PhotoRecord.COLUMNS = tuple(f.name for f in fields(PhotoRecord))


def source_csv_path(source: str) -> Path:
    return SOURCES_DIR / f"{source}.csv"


class RecordWriter:
    """Append-only CSV writer that survives interruption.

    Rows are flushed immediately, so a killed download loses at most the row in
    flight. ``existing_ids`` lets adapters skip work already done on restart.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.existing_ids: set[str] = set()
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open(newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                if tuple(reader.fieldnames or ()) != PhotoRecord.COLUMNS:
                    raise ValueError(
                        f"{self.path} has columns {reader.fieldnames}, expected "
                        f"{list(PhotoRecord.COLUMNS)}; refusing to append"
                    )
                self.existing_ids = {row["id"] for row in reader}
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=PhotoRecord.COLUMNS)
        if new_file:
            self._writer.writeheader()
            self._fh.flush()

    def write(self, record: PhotoRecord) -> None:
        if record.id in self.existing_ids:
            return
        self._writer.writerow(asdict(record))
        self._fh.flush()
        self.existing_ids.add(record.id)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> RecordWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def iter_records(path: Path) -> Iterator[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)
