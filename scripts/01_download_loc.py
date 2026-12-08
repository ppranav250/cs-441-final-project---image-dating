"""Download dated photographs from the Library of Congress (loc.gov JSON API).

Fills each decade (1860s-1990s) up to ``download.target_per_decade_per_source``
photos, writing images to ``data/images/loc/`` and metadata rows to
``metadata/sources/loc.csv``. Safe to interrupt and re-run: finished photos are
skipped and search pages are served from ``data/cache/loc/``.

Examples
--------
    uv run python scripts/01_download_loc.py --limit-per-decade 15   # smoke test
    uv run python scripts/01_download_loc.py --decades 1860 1870 --dry-run
    uv run python scripts/01_download_loc.py                          # full run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from photodate import paths
from photodate.config import DataConfig, load_data_config
from photodate.data.http import PoliteSession, build_user_agent
from photodate.data.schema import SOURCES_DIR, RecordWriter, iter_records, source_csv_path
from photodate.data.sources.loc import (
    API_REQUESTS_PER_MINUTE,
    IMAGE_REQUESTS_PER_MINUTE,
    SOURCE,
    LocBlockedError,
    LocDownloader,
    LocSearchClient,
    SearchCache,
    format_summary,
    make_image_fetcher,
    polite_interval,
    write_json_atomic,
)
from photodate.logs import get_logger, setup_logging

log = get_logger("01_download_loc")

EXIT_INTERRUPTED = 130
EXIT_BLOCKED = 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n\n".join(__doc__.split("\n\n")[1:]),
    )
    parser.add_argument(
        "--decades",
        type=int,
        nargs="+",
        metavar="YEAR",
        help="decade start years to fill, e.g. 1860 1990 (default: all in configs/data.yaml)",
    )
    parser.add_argument(
        "--limit-per-decade",
        type=int,
        metavar="N",
        help="override the per-decade target (smoke tests)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="search and label only: no image downloads, no CSV rows",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="image download threads (shared rate limit; default: sources.loc.image_workers)",
    )
    parser.add_argument(
        "--max-collection-share",
        type=float,
        default=None,
        help="soft cap on one collection's share of a decade "
        "(default: sources.loc.max_collection_share)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    if args.limit_per_decade is not None and args.limit_per_decade <= 0:
        parser.error("--limit-per-decade must be positive")
    if args.workers is not None and args.workers <= 0:
        parser.error("--workers must be positive")
    if args.max_collection_share is not None and not 0 < args.max_collection_share <= 1:
        parser.error("--max-collection-share must be in (0, 1]")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    cfg = load_data_config()

    all_decades = cfg.labels.decades
    decades = args.decades or all_decades
    unknown = sorted(set(decades) - set(all_decades))
    if unknown:
        log.error("unknown decades %s; valid: %s", unknown, all_decades)
        return 1
    target = args.limit_per_decade or cfg.download.target_per_decade_per_source
    workers = args.workers or cfg.sources.loc.image_workers
    max_collection_share = args.max_collection_share or cfg.sources.loc.max_collection_share

    user_agent = build_user_agent(str(cfg.sources.wikimedia.contact_url))
    api_interval = polite_interval(cfg.sources.loc.min_interval_s, API_REQUESTS_PER_MINUTE)
    image_interval = polite_interval(0.0, IMAGE_REQUESTS_PER_MINUTE)
    if api_interval > cfg.sources.loc.min_interval_s:
        log.info(
            "sources.loc.min_interval_s=%.2f s is faster than loc.gov's %d req/min "
            "limit; using %.2f s",
            cfg.sources.loc.min_interval_s,
            API_REQUESTS_PER_MINUTE,
            api_interval,
        )
    csv_path = source_csv_path(SOURCE)
    summary_path = SOURCES_DIR / (
        f"{SOURCE}_summary.dry_run.json" if args.dry_run else f"{SOURCE}_summary.json"
    )
    existing_rows = list(iter_records(csv_path)) if csv_path.exists() else []

    with (
        _session(cfg, user_agent, api_interval, pool_size=1) as api,
        _session(cfg, user_agent, image_interval, pool_size=workers) as img,
    ):
        writer = None if args.dry_run else RecordWriter(csv_path)
        client = LocSearchClient(
            api, str(cfg.sources.loc.api_base), SearchCache(paths.CACHE_DIR / SOURCE / "search")
        )
        downloader = LocDownloader(
            cfg=cfg,
            client=client,
            fetch_image=make_image_fetcher(img),
            writer=writer,
            image_path=lambda photo_id: paths.image_path(SOURCE, photo_id),
            existing_rows=existing_rows,
            decades=decades,
            target=target,
            dry_run=args.dry_run,
            workers=workers,
            max_collection_share=max_collection_share,
        )
        log.info(
            "LoC: decades %s, target %d/decade, %d rows already in %s, API every %.2f s, "
            "images every %.2f s on %d threads%s",
            decades,
            target,
            len(existing_rows),
            _rel(csv_path),
            api_interval,
            image_interval,
            workers,
            " (DRY RUN)" if args.dry_run else "",
        )
        exit_code = 0
        try:
            downloader.run()
        except KeyboardInterrupt:
            log.warning("interrupted; state is consistent, re-run to resume")
            exit_code = EXIT_INTERRUPTED
        except LocBlockedError as exc:
            log.error("%s", exc)
            exit_code = EXIT_BLOCKED
        finally:
            if writer is not None:
                writer.close()
            summary = downloader.stats.to_dict(client.stats, decades)
            write_json_atomic(summary, summary_path)

    print(format_summary(summary))
    print(f"\nsummary written to {_rel(summary_path)}")
    return exit_code


def _session(
    cfg: DataConfig, user_agent: str, min_interval_s: float, *, pool_size: int
) -> PoliteSession:
    return PoliteSession(
        user_agent=user_agent,
        min_interval_s=min_interval_s,
        timeout_s=cfg.download.http_timeout_s,
        max_retries=cfg.download.max_retries,
        backoff_factor=cfg.download.backoff_factor,
        pool_size=pool_size,
    )


def _rel(path: Path) -> str:
    """Repo-relative path for logs (never leak a local absolute path)."""
    try:
        return str(path.relative_to(paths.PROJECT_ROOT))
    except ValueError:
        return path.name


if __name__ == "__main__":
    sys.exit(main())
