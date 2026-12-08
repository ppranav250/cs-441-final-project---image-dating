"""Human baseline: date test photos by eye in a local web page.

Shows configs/human_baseline.yaml's n_photos test photos one at a time, with no
metadata, and saves each year guess to results/human_baseline/guesses.csv.
Progress is saved after every guess; rerun to resume. To start over, delete
results/human_baseline/guesses.csv (the sample in sample.csv is kept).

    uv run python scripts/06_human_baseline.py            # opens the browser
    uv run python scripts/06_human_baseline.py --status   # answered / total
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
import webbrowser
from pathlib import Path

from photodate import paths
from photodate.config import load_data_config, load_human_baseline_config
from photodate.human.app import BaselineApp, BaselineServer, load_photos
from photodate.human.sampling import (
    SampleError,
    load_or_create_sample,
    load_test_photos,
    read_sample,
)
from photodate.human.store import GuessError, GuessStore
from photodate.logs import setup_logging

log = logging.getLogger("human_baseline")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="To start over, delete results/human_baseline/guesses.csv.",
    )
    parser.add_argument("--port", type=int, default=None, help="default: from the config")
    parser.add_argument("--no-browser", action="store_true", help="only print the URL")
    parser.add_argument("--status", action="store_true", help="print answered / total and exit")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    # Testing aid: run against a scratch directory instead of the real results.
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("--port must be in 0..65535 (0 picks a free port)")
    return args


def status(results_dir: Path, n_photos: int, min_year: int, max_year: int) -> int:
    """Print progress without creating any file."""
    sample_csv = paths.human_sample_path(results_dir)
    guesses_csv = paths.human_guesses_path(results_dir)
    if not sample_csv.exists():
        if guesses_csv.exists():
            log.error("%s exists without %s", guesses_csv, sample_csv)
            return 1
        print(f"0 / {n_photos} (not started)")
        return 0
    store = GuessStore(guesses_csv, read_sample(sample_csv), min_year, max_year)
    progress = store.progress()
    print(f"{progress.answered} / {progress.total}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    cfg = load_human_baseline_config()
    labels = load_data_config().labels
    results_dir: Path = args.results_dir or paths.HUMAN_BASELINE_DIR
    photos_csv = paths.METADATA_DIR / "photos.csv"
    try:
        if args.status:
            return status(results_dir, cfg.n_photos, labels.min_year, labels.max_year)
        if not photos_csv.exists():
            log.error("%s not found; run scripts/04_split.py first", photos_csv)
            return 1
        test = load_test_photos(photos_csv)
        photo_ids = load_or_create_sample(
            test,
            paths.human_sample_path(results_dir),
            cfg.n_photos,
            cfg.seed,
            labels.decades,
        )
        source_of = dict(zip(test["id"], test["source"], strict=True))
        images = load_photos([paths.image_path(source_of[i], i) for i in photo_ids])
        store = GuessStore(
            paths.human_guesses_path(results_dir), photo_ids, labels.min_year, labels.max_year
        )
        server = BaselineServer(
            BaselineApp(store, images),
            cfg.host,
            cfg.port if args.port is None else args.port,
        )
    except (SampleError, GuessError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    except OSError as exc:  # most often: the port is already in use
        log.error("cannot start the server: %s (try --port)", exc)
        return 1

    progress = store.progress()
    print(f"Human baseline: {progress.answered} / {progress.total} answered.", flush=True)
    print(f"Open {server.url}  (Ctrl-C to stop; progress is saved after every guess)", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    with server, contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    progress = store.progress()
    print(f"\nStopped. {progress.answered} / {progress.total} guesses saved to {store.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
