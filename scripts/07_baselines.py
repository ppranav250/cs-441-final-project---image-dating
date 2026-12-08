"""Stage 3 baselines: sweep hyperparameters on val, then score each selected model on test once.

Baselines: the median train year; ridge, multinomial logistic (argmax and
expected-year decoders) and cosine KNN on cached CLIP ViT-B/32 embeddings; and a
random forest on per-image pixel statistics (computed once into
data/cache/image_stats.csv). Grids live in configs/baselines.yaml. Outputs go
to results/baselines/. The script refuses to run once the test outputs exist;
use --val-only to iterate on the sweep without touching test.

    uv run python scripts/07_baselines.py [--val-only]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

from photodate import paths
from photodate.baselines import pipeline
from photodate.config import load_baselines_config, load_data_config
from photodate.data.embeddings import EmbeddingCache, cache_path
from photodate.logs import setup_logging

log = logging.getLogger("baselines")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="baselines config YAML")
    parser.add_argument("--data-config", type=Path, default=None, help="data config YAML")
    parser.add_argument("--photos", type=Path, default=paths.METADATA_DIR / "photos.csv")
    parser.add_argument("--embeddings-dir", type=Path, default=paths.EMBEDDINGS_DIR)
    parser.add_argument("--stats-cache", type=Path, default=pipeline.stats_cache_path())
    parser.add_argument("--out-dir", type=Path, default=paths.BASELINES_DIR)
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="run the val sweep and write val outputs only; never touch test",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return parser.parse_args(argv)


def _fmt(scores: dict[str, float] | None, *, ci: bool) -> str:
    if scores is None:
        return f"{'-':>8} {'-':>16} {'-':>6} {'-':>6}" if ci else f"{'-':>8} {'-':>6} {'-':>6}"
    mae = f"{scores['mae']:>8.2f}"
    interval = f" [{scores['mae_ci_low']:6.2f}, {scores['mae_ci_high']:6.2f}]" if ci else ""
    return f"{mae}{interval} {scores['within10']:>6.3f} {scores['decade_acc']:>6.3f}"


def print_report(report: dict[str, Any]) -> None:
    """Val and test metrics per final model (test columns are '-' in a val-only run)."""
    print(
        f"\n{'model':<24} {'val MAE':>8} {'w10':>6} {'dec':>6}   "
        f"{'test MAE [95% CI]':>25} {'w10':>6} {'dec':>6}"
    )
    for name, entry in report["models"].items():
        print(f"{name:<24} {_fmt(entry['val'], ci=False)}   {_fmt(entry.get('test'), ci=True)}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    start = time.perf_counter()
    cfg = load_baselines_config(args.config)
    data_cfg = load_data_config(args.data_config)
    try:
        pipeline.check_test_unused(args.out_dir)
    except pipeline.TestSetAlreadyUsedError as exc:
        log.error("%s", exc)
        return 2

    photos = pipeline.load_photos(args.photos, data_cfg.labels)
    emb_file = cache_path(
        data_cfg.dedup.clip_model, data_cfg.dedup.clip_pretrained, args.embeddings_dir
    )
    if not emb_file.exists():
        log.error("%s not found; run scripts/03_dedup.py first", emb_file)
        return 1
    embeddings = EmbeddingCache.load(emb_file)
    stats = pipeline.compute_image_stats(photos, cfg, args.stats_cache)

    try:
        report = pipeline.run_baselines(
            photos,
            embeddings,
            stats,
            cfg=cfg,
            labels=data_cfg.labels,
            out_dir=args.out_dir,
            val_only=args.val_only,
        )
    except pipeline.TestSetAlreadyUsedError as exc:
        log.error("%s", exc)
        return 2

    print_report(report)
    print(f"\nWrote {args.out_dir} in {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
