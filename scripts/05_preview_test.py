"""Render a contact sheet of random test photos captioned with label and source.

Reads metadata/photos.csv (from 04_split.py) and writes
data/previews/test_preview_<n>.jpg (git-ignored: images are not redistributed).

    uv run python scripts/05_preview_test.py --n 20 --seed 0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from photodate import paths
from photodate.data.dedup import image_paths, read_records_csv
from photodate.data.preview import (
    SheetLayout,
    caption_lines,
    contact_sheet,
    preview_path,
    sample_rows,
)
from photodate.logs import setup_logging

log = logging.getLogger("preview")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=20, help="number of photos (default: 20)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default: 0)")
    parser.add_argument("--columns", type=int, default=SheetLayout().columns)
    parser.add_argument("--width", type=int, default=SheetLayout().width, help="sheet width in px")
    parser.add_argument("--photos", type=Path, default=paths.METADATA_DIR / "photos.csv")
    parser.add_argument("--out", type=Path, default=None, help="default: data/previews/...")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args(argv)
    if args.n < 1 or args.columns < 1:
        parser.error("--n and --columns must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    if not args.photos.exists():
        log.error("%s not found; run scripts/04_split.py first", args.photos)
        return 1
    photos = read_records_csv(args.photos)
    subset = photos[photos["split"] == "test"]
    if subset.empty:
        log.error("no test photos in %s", args.photos)
        return 1
    chosen = sample_rows(subset, args.n, args.seed)
    if len(chosen) < args.n:
        log.warning("only %d test photos available", len(chosen))
    items = [
        (path, caption_lines(row))
        for path, (_, row) in zip(image_paths(chosen), chosen.iterrows(), strict=True)
    ]
    sheet = contact_sheet(items, SheetLayout(columns=args.columns, width=args.width))
    out = args.out or preview_path(args.n)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="JPEG", quality=90, optimize=True)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
