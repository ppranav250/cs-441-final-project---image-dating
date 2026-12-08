"""Run every Stage 3 baseline: sweep on val, then score each selected model on test once.

Outputs (all written atomically to ``out_dir``):

- ``val_grid.csv``: every hyperparameter setting tried, with its val metrics;
- ``val_predictions.csv`` / ``test_predictions.csv``: ``id, year, decade,
  source`` plus one ``pred_<model>`` column per final model;
- ``metrics.json``: selected hyperparameters, val metrics and test metrics
  (MAE with a bootstrap confidence interval) per final model.

``test_predictions.csv`` and ``metrics.json`` mark the test set as used: while
either exists, no run (not even a val-only one, whose outputs would no longer
match them) is allowed.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from photodate import paths
from photodate.baselines import image_stats, models
from photodate.config import BaselinesConfig, LabelConfig
from photodate.data.dedup import write_csv_atomic, write_json_atomic
from photodate.data.embeddings import EmbeddingCache
from photodate.eval.metrics import bootstrap_ci, decade_of, summary

log = logging.getLogger(__name__)

VAL_GRID = "val_grid.csv"
VAL_PREDICTIONS = "val_predictions.csv"
TEST_PREDICTIONS = "test_predictions.csv"
METRICS = "metrics.json"
ID_COLUMNS: tuple[str, ...] = ("id", "year", "decade", "source")
SPLITS: tuple[str, ...] = ("train", "val", "test")
_NORM_TOLERANCE = 1e-3


class TestSetAlreadyUsedError(RuntimeError):
    """The test outputs exist: the selected baselines were already scored on test."""


def stats_cache_path() -> Path:
    """Default location of the per-image statistics cache."""
    return paths.CACHE_DIR / "image_stats.csv"


def check_test_unused(out_dir: Path) -> None:
    """Raise ``TestSetAlreadyUsedError`` if any test output already exists in ``out_dir``."""
    existing = [out_dir / name for name in (TEST_PREDICTIONS, METRICS)]
    existing = [p for p in existing if p.exists()]
    if existing:
        names = ", ".join(p.name for p in existing)
        raise TestSetAlreadyUsedError(
            f"{names} already exist in {out_dir}: the selected baselines have been "
            "evaluated on the test set, which happens only once. If a re-run is "
            "deliberate (e.g. after a data change), delete these files by hand and "
            "log the re-run in the README."
        )


def load_photos(photos_csv: Path, labels: LabelConfig) -> pd.DataFrame:
    """``photos.csv`` reduced to the columns used here, with integrity checks."""
    frame = pd.read_csv(photos_csv, dtype={"id": str, "source": str, "split": str})
    missing = {*ID_COLUMNS, "split"} - set(frame.columns)
    if missing:
        raise ValueError(f"{photos_csv.name} lacks columns {sorted(missing)}")
    frame = frame[[*ID_COLUMNS, "split"]].copy()
    frame["year"] = frame["year"].astype(np.float64)
    frame["decade"] = frame["decade"].astype(np.int64)
    if frame["id"].duplicated().any():
        raise ValueError(f"{photos_csv.name} has duplicate ids")
    unknown = set(frame["split"]) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown splits {sorted(unknown)}")
    if not frame["year"].between(labels.min_year, labels.max_year).all():
        raise ValueError(f"years outside [{labels.min_year}, {labels.max_year}]")
    if (decade_of(frame["year"]) != frame["decade"].to_numpy()).any():
        raise ValueError("decade column disagrees with year")
    for split in SPLITS:
        if not (frame["split"] == split).any():
            raise ValueError(f"split {split!r} is empty")
    train_decades = set(frame.loc[frame["split"] == "train", "decade"].tolist())
    if train_decades != set(labels.decades):
        raise ValueError(f"train covers decades {sorted(train_decades)}, expected {labels.decades}")
    return frame.reset_index(drop=True)


def compute_image_stats(
    photos: pd.DataFrame,
    cfg: BaselinesConfig,
    cache_file: Path,
    *,
    progress: bool = True,
) -> pd.DataFrame:
    """Pixel statistics for every photo (index ``id``), from the cache where possible."""
    files = [
        paths.image_path(source, photo_id)
        for source, photo_id in zip(photos["source"], photos["id"], strict=True)
    ]
    return image_stats.load_image_stats(
        photos["id"].tolist(),
        files,
        cache_file=cache_file,
        workers=cfg.n_jobs,
        chunksize=cfg.image_stats.chunksize,
        checkpoint_every=cfg.image_stats.checkpoint_every,
        progress=progress,
    )


def build_features(
    frame: pd.DataFrame, embeddings: EmbeddingCache, stats: pd.DataFrame
) -> models.Features:
    """Embeddings (looked up by id) and pixel statistics for the photos in ``frame``."""
    ids = frame["id"].tolist()
    vectors = embeddings.lookup(ids)  # KeyError naming the missing ids
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if not np.allclose(norms, 1.0, atol=_NORM_TOLERANCE):
        raise ValueError("embeddings are not L2-normalised")
    absent = pd.Index(ids).difference(stats.index)
    if len(absent):
        raise KeyError(f"{len(absent)} ids have no image statistics (first: {list(absent[:5])})")
    return models.Features(
        vectors,
        stats.loc[ids, list(image_stats.FEATURES)].to_numpy(dtype=np.float64),
    )


def run_sweeps(
    train: pd.DataFrame,
    x_train: models.Features,
    val: pd.DataFrame,
    x_val: models.Features,
    *,
    cfg: BaselinesConfig,
    labels: LabelConfig,
) -> models.SweepResult:
    """Fit every grid point on train, score on val, keep the val-best per final model."""
    y_train = train["year"].to_numpy(np.float64)
    y_val = val["year"].to_numpy(np.float64)
    clip: models.Clip = (
        (float(labels.min_year), float(labels.max_year)) if cfg.clip_to_label_range else None
    )
    result = models.SweepResult()
    train_xy = (x_train, y_train, x_val, y_val)
    steps = (
        ("median", lambda: models.sweep_median(y_train, y_val)),
        ("ridge", lambda: models.sweep_ridge(*train_xy, cfg=cfg.ridge, clip=clip)),
        (
            "logistic",
            lambda: models.sweep_logistic(
                x_train, train["decade"].to_numpy(), x_val, y_val, cfg=cfg.logistic, clip=clip
            ),
        ),
        ("knn", lambda: models.sweep_knn(*train_xy, cfg=cfg.knn, clip=clip)),
        (
            "random forest",
            lambda: models.sweep_forest(
                *train_xy,
                cfg=cfg.random_forest,
                feature_names=image_stats.FEATURES,
                n_jobs=cfg.n_jobs,
                seed=cfg.seed,
                clip=clip,
            ),
        ),
    )
    for name, step in steps:
        start = time.perf_counter()
        result.extend(step())
        log.info("%s sweep: %.1f s", name, time.perf_counter() - start)
    return result


def grid_table(
    rows: Sequence[models.GridRow], selected: dict[str, models.Selected]
) -> pd.DataFrame:
    """One row per grid point: model, params (JSON), val metrics, selected flag."""
    records = []
    for row in rows:
        chosen = selected[row.model].params == row.params
        records.append(
            {
                "model": row.model,
                "params": json.dumps(row.params, sort_keys=True),
                **row.metrics,
                "selected": chosen,
            }
        )
    return pd.DataFrame.from_records(records)


def predictions_table(frame: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """``id, year, decade, source`` plus ``pred_<model>`` columns in reporting order."""
    out = frame[list(ID_COLUMNS)].reset_index(drop=True).copy()
    for name in models.MODEL_NAMES:
        out[f"pred_{name}"] = preds[name]
    return out


def run_baselines(
    photos: pd.DataFrame,
    embeddings: EmbeddingCache,
    stats: pd.DataFrame,
    *,
    cfg: BaselinesConfig,
    labels: LabelConfig,
    out_dir: Path,
    val_only: bool = False,
) -> dict[str, Any]:
    """Sweep every baseline on val, write val outputs and (unless ``val_only``) test outputs.

    Returns the content of ``metrics.json`` (without test entries when ``val_only``).
    """
    check_test_unused(out_dir)
    frames = {s: photos[photos["split"] == s].reset_index(drop=True) for s in SPLITS}
    with threadpool_limits(limits=cfg.n_jobs):
        x_train = build_features(frames["train"], embeddings, stats)
        x_val = build_features(frames["val"], embeddings, stats)
        sweep = run_sweeps(frames["train"], x_train, frames["val"], x_val, cfg=cfg, labels=labels)
        if set(sweep.selected) != set(models.MODEL_NAMES):
            raise RuntimeError(f"sweep produced models {sorted(sweep.selected)}")

        write_csv_atomic(grid_table(sweep.rows, sweep.selected), out_dir / VAL_GRID)
        val_preds = {name: sel.val_pred for name, sel in sweep.selected.items()}
        write_csv_atomic(predictions_table(frames["val"], val_preds), out_dir / VAL_PREDICTIONS)
        report = _report(sweep, frames, cfg)
        if val_only:
            log.info("val-only run: the test set was not touched")
            return report

        # The single test evaluation. Re-check in case another run finished meanwhile.
        check_test_unused(out_dir)
        x_test = build_features(frames["test"], embeddings, stats)
        y_test = frames["test"]["year"].to_numpy(np.float64)
        test_preds = {name: sel.predictor(x_test) for name, sel in sweep.selected.items()}
    # Written first: from here on the test set counts as used, even if scoring fails.
    write_csv_atomic(predictions_table(frames["test"], test_preds), out_dir / TEST_PREDICTIONS)

    for name, pred in test_preds.items():
        _, low, high = bootstrap_ci(
            pred,
            y_test,
            n_resamples=cfg.bootstrap.n_resamples,
            level=cfg.bootstrap.level,
            seed=cfg.bootstrap.seed,
        )
        report["models"][name]["test"] = {
            **summary(pred, y_test),
            "mae_ci_low": low,
            "mae_ci_high": high,
        }
    write_json_atomic(report, out_dir / METRICS)
    return report


def _report(
    sweep: models.SweepResult, frames: dict[str, pd.DataFrame], cfg: BaselinesConfig
) -> dict[str, Any]:
    return {
        "selection": f"lowest val {models.SELECTION_METRIC}; ties go to the earlier grid entry",
        "n_photos": {split: len(frame) for split, frame in frames.items()},
        "image_stat_features": list(image_stats.FEATURES),
        "test_mae_ci": {
            "method": "percentile bootstrap over test photos",
            "level": cfg.bootstrap.level,
            "n_resamples": cfg.bootstrap.n_resamples,
            "seed": cfg.bootstrap.seed,
        },
        "models": {
            name: {
                "params": sweep.selected[name].params,
                "val": sweep.selected[name].val_metrics,
                **sweep.selected[name].extra,
            }
            for name in models.MODEL_NAMES
        },
    }
