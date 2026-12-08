"""Split the de-duplicated pool into train/val/test and verify there is no leakage.

Reads metadata/pool.csv (from 03_dedup.py) and the cached CLIP embeddings,
groups look-alike photos (cosine above dedup.group_threshold, union-find),
assigns whole groups to splits under per-decade quotas, then writes
metadata/photos.csv (pool columns + group_id, group_size, split) and
metadata/dataset_summary.csv (decade x source counts per split). The leakage
check (no cross-split pair above group_threshold, no shared sha256, no
repeated id) runs before anything is written; on failure the script exits
non-zero and leaves the previous outputs untouched.

    uv run python scripts/04_split.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from photodate import paths
from photodate.config import load_data_config
from photodate.data import split
from photodate.data.dedup import find_near_duplicate_pairs, read_records_csv, write_csv_atomic
from photodate.data.embeddings import cache_path, load_embeddings
from photodate.logs import setup_logging

log = logging.getLogger("split")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="data config YAML")
    parser.add_argument("--metadata-dir", type=Path, default=paths.METADATA_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=paths.EMBEDDINGS_DIR)
    parser.add_argument(
        "--test-max-fraction",
        type=float,
        default=None,
        help="override split.test_max_fraction from the config",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    cfg = load_data_config(args.config)
    pool_path = args.metadata_dir / "pool.csv"
    if not pool_path.exists():
        log.error("%s not found; run scripts/03_dedup.py first", pool_path)
        return 1
    pool = read_records_csv(pool_path)
    threshold = cfg.dedup.group_threshold

    if len(pool):
        pool_vectors = load_embeddings(
            pool["id"].tolist(),
            sha256=pool["sha256"].tolist(),
            path=cache_path(cfg.dedup.clip_model, cfg.dedup.clip_pretrained, args.embeddings_dir),
        )
    else:
        log.warning("pool is empty; writing empty outputs")
        pool_vectors = np.empty((0, 0), dtype=np.float32)
    i, j, _ = find_near_duplicate_pairs(pool_vectors, threshold)
    log.info("%d look-alike pairs above cosine %.3f", len(i), threshold)
    groups = split.lookalike_groups(len(pool), i, j)

    photos = split.apply_split(
        pool,
        groups,
        seed=cfg.seed,
        test_cap=cfg.split.test_per_decade_max,
        test_max_fraction=(
            cfg.split.test_max_fraction
            if args.test_max_fraction is None
            else args.test_max_fraction
        ),
        val_fraction=cfg.split.val_fraction,
        max_eval_group_size=cfg.split.max_eval_group_size,
    )
    vectors = pool_vectors[pd.Index(pool["id"]).get_indexer(photos["id"])]
    try:
        split.assert_no_leakage(photos, vectors, threshold)
    except split.LeakageError as exc:
        log.error("%s", exc)
        return 2

    summary = split.split_summary(photos)
    write_csv_atomic(photos, args.metadata_dir / "photos.csv")
    write_csv_atomic(summary, args.metadata_dir / "dataset_summary.csv")

    print("\nPhotos per decade and split:")
    print(split.format_split_table(summary))
    print("\n" + split.group_stats(photos, cfg.split.max_eval_group_size).describe())
    below = split.decades_below_target(summary, cfg.split.test_per_decade_min)
    absent = sorted(set(cfg.labels.decades) - set(summary["decade"]))
    if below:
        log.warning(
            "decades below the %d-photo test target (too few photos): %s",
            cfg.split.test_per_decade_min,
            {f"{d}s": n for d, n in below.items()},
        )
    if absent:
        log.warning("decades with no photos at all: %s", [f"{d}s" for d in absent])
    print(f"\nWrote {args.metadata_dir / 'photos.csv'} ({len(photos)} photos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
