"""One-off: remove source JPEG comments from images saved before Stage 1 stopped copying them.

Strips COM (and non-essential APPn) segments from every image listed in
``metadata/sources/*.csv`` losslessly (``photodate.data.jpeg.strip_file``
verifies the decoded pixels are unchanged), then rewrites the old sha256
values in the metadata CSVs and the CLIP embedding cache. Only sha256 strings
change in those files; every other byte is kept. Idempotent: a second run
changes nothing.

    uv run python scripts/maintenance/strip_jpeg_comments.py
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from photodate import paths
from photodate.config import load_data_config
from photodate.data.embeddings import EmbeddingCache, cache_path
from photodate.data.jpeg import strip_file
from photodate.logs import setup_logging

log = logging.getLogger("strip_jpeg_comments")
_SHA = re.compile(r"\b[0-9a-f]{64}\b")


def rewrite_sha(path: Path, mapping: dict[str, str]) -> int:
    """Replace old sha256 strings in ``path`` (bytes otherwise untouched); return count."""
    text = path.read_bytes().decode("utf-8")
    count = 0

    def swap(match: re.Match[str]) -> str:
        nonlocal count
        new = mapping.get(match[0])
        if new is None:
            return match[0]
        count += 1
        return new

    updated = _SHA.sub(swap, text)
    if count:
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(updated.encode("utf-8"))
        tmp.replace(path)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args(argv)
    setup_logging(args.log_level)

    sources = sorted((paths.METADATA_DIR / "sources").glob("*.csv"))
    records = pd.concat(
        [pd.read_csv(p, usecols=["id", "source", "sha256"], dtype=str) for p in sources],
        ignore_index=True,
    )
    mapping: dict[str, str] = {}
    changed = missing = 0
    for i, (pid, source, old) in enumerate(records.itertuples(index=False), start=1):
        path = paths.image_path(source, pid)
        if not path.exists():
            missing += 1
            continue
        was_changed, new = strip_file(path)
        changed += was_changed
        if new != old:
            if mapping.get(old, new) != new:
                raise RuntimeError(f"sha256 {old} maps to two different files")
            mapping[old] = new
        if i % 5000 == 0:
            log.info("%d/%d checked, %d stripped", i, len(records), changed)
    log.info(
        "%d files stripped, %d already clean, %d missing",
        changed,
        len(records) - changed - missing,
        missing,
    )

    # pool.csv is a git-ignored intermediate of 03_dedup; keep it consistent if present.
    candidates = [*sources, paths.METADATA_DIR / "photos.csv", paths.METADATA_DIR / "pool.csv"]
    metadata_files = [p for p in candidates if p.exists()]
    for path in metadata_files:
        log.info(
            "%s: %d sha256 values updated",
            path.relative_to(paths.PROJECT_ROOT),
            rewrite_sha(path, mapping),
        )

    dedup = load_data_config().dedup
    cache_file = cache_path(dedup.clip_model, dedup.clip_pretrained)
    if cache_file.exists():
        cache = EmbeddingCache.load(cache_file)
        new_sha = np.array([mapping.get(s, s) for s in cache.sha256], dtype=cache.sha256.dtype)
        EmbeddingCache(cache.ids, new_sha, cache.vectors).save(cache_file)
        log.info("embedding cache: %d sha256 values updated", int((new_sha != cache.sha256).sum()))

    photos = pd.read_csv(paths.METADATA_DIR / "photos.csv", usecols=["sha256", "split"])
    duplicated = int(photos["sha256"].duplicated().sum())
    shared = int(photos.drop_duplicates(["sha256", "split"])["sha256"].duplicated().sum())
    log.info("photos.csv: %d duplicated sha256, %d shared across splits", duplicated, shared)
    return 0 if duplicated == 0 and shared == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
