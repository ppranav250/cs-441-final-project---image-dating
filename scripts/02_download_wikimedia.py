"""Download labelled historical photographs from Wikimedia Commons.

Walks the per-year categories ``Category:<YYYY> photographs`` (1860-1999), labels
each file with the category year when its own date agrees, and saves a 256 px
JPEG per photo plus a row in ``metadata/sources/wikimedia.csv``. Resumable: rows
already in the CSV are skipped and count toward each decade's target, and API
responses are cached under ``data/cache/wikimedia``.

Examples::

    uv run python scripts/02_download_wikimedia.py --limit-per-decade 15  # smoke test
    uv run python scripts/02_download_wikimedia.py --decades 1860 1870 --dry-run
    uv run python scripts/02_download_wikimedia.py                         # full run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

from photodate.config import load_data_config
from photodate.data.schema import SOURCES_DIR, source_csv_path
from photodate.data.sources.wikimedia import (
    MEDIA_MAX_CONCURRENCY,
    SOURCE,
    HarvestSettings,
    format_summary,
    run_download,
)
from photodate.logs import setup_logging

SUMMARY_PATH = SOURCES_DIR / f"{SOURCE}_summary.json"
EXIT_INTERRUPTED = 130


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--decades",
        type=int,
        nargs="+",
        metavar="DECADE",
        help="decade start years to fill, e.g. 1860 1990 (default: all in configs/data.yaml)",
    )
    parser.add_argument(
        "--limit-per-decade",
        type=int,
        metavar="N",
        help="cap the per-decade target below download.target_per_decade_per_source",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="discover and label only: no image downloads, CSV untouched",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="category levels to descend below Category:<YYYY> photographs (default: from config)",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=None,
        help="files fetched per category visit (default: from config)",
    )
    parser.add_argument(
        "--max-per-category",
        type=int,
        default=None,
        help="most photos saved from one category (default: from config)",
    )
    parser.add_argument(
        "--thumb-workers",
        type=int,
        choices=range(1, MEDIA_MAX_CONCURRENCY + 1),
        default=None,
        help="concurrent thumbnail downloads; the media policy allows at most 2",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="do not read or write the API response cache"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity (default: %(default)s)",
    )
    return parser.parse_args(argv)


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    log = logging.getLogger("download_wikimedia")
    cfg = load_data_config()

    decades = args.decades or cfg.labels.decades
    unknown = sorted(set(decades) - set(cfg.labels.decades))
    if unknown:
        log.error("unknown decades %s; valid: %s", unknown, cfg.labels.decades)
        return 2
    target = cfg.download.target_per_decade_per_source
    if args.limit_per_decade is not None:
        if args.limit_per_decade < 1:
            log.error("--limit-per-decade must be >= 1")
            return 2
        target = min(target, args.limit_per_decade)

    try:
        settings = HarvestSettings.from_config(
            cfg.sources.wikimedia,
            max_depth=args.max_depth,
            page_size=args.page_size,
            max_saved_per_category=args.max_per_category,
            thumb_workers=args.thumb_workers,
            use_cache=not args.no_cache,
        )
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    stats = run_download(
        cfg,
        settings,
        decades=sorted(decades),
        target=target,
        dry_run=args.dry_run,
        csv_path=source_csv_path(SOURCE),
    )
    print(format_summary(stats))
    if not args.dry_run:
        write_json_atomic(SUMMARY_PATH, stats.to_dict())
        log.info("summary written to %s", SUMMARY_PATH.name)
    return EXIT_INTERRUPTED if stats.interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
