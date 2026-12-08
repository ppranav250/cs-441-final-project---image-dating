"""Merge all source CSVs and remove exact and near-duplicate photos.

Reads metadata/sources/*.csv, embeds images with CLIP (cached and incremental,
computed in a separate process), clusters exact copies and pairs with cosine
above dedup.duplicate_threshold with FAISS + union-find, keeps one photo per
cluster, and writes:

- metadata/pool.csv           kept photos (PhotoRecord columns + cluster_id, cluster_size)
- metadata/duplicates.csv     dropped_id, kept_id, cluster_id, cosine, reason
- metadata/dedup_summary.json counts before/after per source and decade

Idempotent: re-running with unchanged inputs rewrites identical outputs and
embeds nothing new.

    uv run python scripts/03_dedup.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from photodate import paths
from photodate.config import load_data_config
from photodate.data import dedup
from photodate.data.embeddings import (
    EmbedItem,
    cache_path,
    default_num_workers,
    load_embeddings,
    update_cache_isolated,
)
from photodate.data.schema import SOURCES_DIR
from photodate.logs import setup_logging

log = logging.getLogger("dedup")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="data config YAML")
    parser.add_argument("--sources-dir", type=Path, default=SOURCES_DIR)
    parser.add_argument("--out-dir", type=Path, default=paths.METADATA_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=paths.EMBEDDINGS_DIR)
    parser.add_argument("--batch-size", type=int, default=None, help="default: dedup.batch_size")
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--no-progress", action="store_true", help="hide the progress bar")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    cfg = load_data_config(args.config)
    threshold = cfg.dedup.duplicate_threshold
    max_disagreement = cfg.labels.max_range_span

    records, load_report = dedup.load_source_records(args.sources_dir, cfg.labels)
    log.info("read %d rows from %s", load_report.rows_read, load_report.files or "no files")
    records, missing = dedup.drop_missing_images(records)

    cache_file = cache_path(cfg.dedup.clip_model, cfg.dedup.clip_pretrained, args.embeddings_dir)
    unreadable = 0
    if len(records):
        items = [
            EmbedItem(rid, sha, str(path))
            for rid, sha, path in zip(
                records["id"], records["sha256"], dedup.image_paths(records), strict=True
            )
        ]
        report = update_cache_isolated(
            items,
            cache_file=cache_file,
            model_name=cfg.dedup.clip_model,
            pretrained=cfg.dedup.clip_pretrained,
            batch_size=args.batch_size or cfg.dedup.batch_size,
            num_workers=args.num_workers,
            progress=not args.no_progress,
        )
        if report.embedded:
            rate = f" at {report.images_per_s:.0f} img/s" if report.images_per_s > 0 else ""
            log.info("embedded %d images%s", report.embedded, rate)
        unreadable = len(report.failed_ids)
        records = records[~records["id"].isin(report.failed_ids)].reset_index(drop=True)

    if len(records):
        vectors = load_embeddings(
            records["id"].tolist(), sha256=records["sha256"].tolist(), path=cache_file
        )
    else:
        log.warning("no usable photos yet; writing empty outputs")
        vectors = np.empty((0, 0), dtype=np.float32)
    pairs = dedup.find_near_duplicate_pairs(vectors, threshold)
    log.info("%d near-duplicate pairs above cosine %.3f", len(pairs[0]), threshold)
    result = dedup.resolve_clusters(
        records, vectors, pairs, max_label_disagreement=max_disagreement
    )

    counts = dedup.decade_source_counts(records, result.pool)
    summary = dedup.build_summary(
        load_report,
        missing,
        unreadable,
        counts,
        result,
        threshold=threshold,
        max_label_disagreement=max_disagreement,
    )
    dedup.write_csv_atomic(result.pool, args.out_dir / "pool.csv")
    dedup.write_csv_atomic(result.duplicates, args.out_dir / "duplicates.csv")
    dedup.write_json_atomic(summary, args.out_dir / "dedup_summary.json")

    print("\nPhotos per decade and source (before -> after de-duplication):")
    print(dedup.format_counts_table(counts))
    print("\nDropped before de-duplication:", summary["dropped_before_dedup"])
    stats = {k: v for k, v in summary["dedup"].items() if k != "clusters_by_size"}
    print("De-duplication:", stats)
    print("Duplicate clusters by size:", summary["dedup"]["clusters_by_size"] or "none")
    print(f"\nWrote {args.out_dir / 'pool.csv'} ({len(result.pool)} photos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
