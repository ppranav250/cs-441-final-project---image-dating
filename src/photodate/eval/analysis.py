"""Stage 5 analysis tables over committed test predictions.

``load_test_frame`` joins every model in ``configs/analysis.yaml`` onto the
test photos (one row per photo, one column per model; NaN where a model did not
predict, e.g. the human baseline outside its 100 photos). The other functions
turn that frame into the tables the results notebook shows. Nothing here runs a
model: test-set discipline holds because only saved predictions are read.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from photodate.config import AnalysisConfig, BootstrapConfig
from photodate.eval.metrics import bootstrap_ci, decade_of, summary
from photodate.eval.stats import PER_PHOTO, holm, paired_bootstrap
from photodate.paths import METADATA_DIR, RESULTS_DIR

PHOTO_COLUMNS = ["year", "decade", "source", "collection"]


def gray(name: str) -> str:
    """Column holding ``name``'s predictions on grayscale copies of the test photos."""
    return f"{name}_gray"


def load_photos(photos_csv: Path = METADATA_DIR / "photos.csv") -> pd.DataFrame:
    return pd.read_csv(photos_csv)


def load_test_frame(
    cfg: AnalysisConfig, photos: pd.DataFrame, results_dir: Path = RESULTS_DIR
) -> pd.DataFrame:
    """Test photos (index ``id``) with one prediction column per configured model."""
    frame = photos.loc[photos["split"] == "test", ["id", *PHOTO_COLUMNS]].set_index("id")
    cache: dict[Path, pd.DataFrame] = {}
    for name, src in cfg.models.items():
        path = results_dir / src.path
        if path not in cache:
            cache[path] = pd.read_csv(path).set_index(src.id_column)
        table = cache[path]
        unknown = table.index.difference(frame.index)
        if len(unknown):
            raise ValueError(f"{name}: {len(unknown)} ids are not test photos, e.g. {unknown[0]}")
        if "year" in table.columns:
            labels = frame.loc[table.index, "year"].to_numpy()
            if not np.allclose(table["year"].to_numpy(), labels):
                raise ValueError(f"{name}: label years disagree with metadata/photos.csv")
        frame[name] = table[src.column].reindex(frame.index)
        if name in cfg.grayscale:
            frame[gray(name)] = table[cfg.grayscale[name]].reindex(frame.index)
    return frame


def _scored(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return frame.loc[frame[column].notna()]


def metrics_table(
    frame: pd.DataFrame, columns: Sequence[str], labels: dict[str, str], boot: BootstrapConfig
) -> pd.DataFrame:
    """MAE with bootstrap CI, within ±10 yr and decade accuracy for each column."""
    rows = []
    for column in columns:
        scored = _scored(frame, column)
        pred, true = scored[column].to_numpy(), scored["year"].to_numpy()
        est, low, high = bootstrap_ci(
            pred, true, n_resamples=boot.n_resamples, level=boot.level, seed=boot.seed
        )
        rows.append(
            {
                "model": column,
                "label": labels.get(column, column),
                "n": len(scored),
                "mae": est,
                "mae_low": low,
                "mae_high": high,
                **{k: v for k, v in summary(pred, true).items() if k != "mae"},
            }
        )
    return pd.DataFrame(rows)


def paired_table(
    frame: pd.DataFrame,
    reference: str,
    comparisons: Sequence[str],
    boot: BootstrapConfig,
    metrics: Sequence[str] = ("mae", "within10"),
) -> pd.DataFrame:
    """Reference minus each comparison, on the photos both predicted.

    ``p_holm`` adjusts across the comparisons, separately for each metric.
    """
    rows = []
    for metric in metrics:
        block: list[dict[str, Any]] = []
        for other in comparisons:
            both = frame.loc[frame[reference].notna() & frame[other].notna()]
            r = paired_bootstrap(
                both[reference].to_numpy(),
                both[other].to_numpy(),
                both["year"].to_numpy(),
                metric,
                n_resamples=boot.n_resamples,
                level=boot.level,
                seed=boot.seed,
            )
            block.append(
                {
                    "reference": reference,
                    "comparison": other,
                    "metric": metric,
                    "n": r.n,
                    "reference_value": r.a,
                    "comparison_value": r.b,
                    "diff": r.diff,
                    "diff_low": r.low,
                    "diff_high": r.high,
                    "p": r.p_value,
                }
            )
        for row, adjusted in zip(block, holm([b["p"] for b in block]), strict=True):
            row["p_holm"] = adjusted
        rows += block
    return pd.DataFrame(rows)


def grouped_metric(
    frame: pd.DataFrame, columns: Sequence[str], by: str, metric: str = "mae"
) -> pd.DataFrame:
    """``metric`` of each column within each value of ``by`` (plus the group size ``n``)."""
    score = PER_PHOTO[metric]
    out = pd.DataFrame({"n": frame.groupby(by).size()})
    for column in columns:
        scored = _scored(frame, column)
        per_photo = pd.Series(
            score(scored[column].to_numpy(), scored["year"].to_numpy()), index=scored.index
        )
        out[column] = per_photo.groupby(scored[by]).mean()
    return out


def decade_adjusted(
    frame: pd.DataFrame, column: str, by: str, boot: BootstrapConfig, min_n: int = 1
) -> pd.DataFrame:
    """Observed MAE per group against the MAE its decade mix predicts.

    The expectation gives each photo the mean absolute error of all test photos
    in its decade, so a group made of hard decades is not mistaken for a hard
    source or collection. The CI resamples the group's photos.
    """
    scored = _scored(frame, column)
    err = (scored[column] - scored["year"]).abs()
    expected = err.groupby(scored["decade"]).transform("mean")
    rows = []
    for group, idx in scored.groupby(by).groups.items():
        if len(idx) < min_n:
            continue
        diff = (err.loc[idx] - expected.loc[idx]).to_numpy()
        rng = np.random.default_rng(boot.seed)
        boot_means = diff[rng.integers(0, diff.size, size=(boot.n_resamples, diff.size))].mean(
            axis=1
        )
        alpha = (1.0 - boot.level) / 2.0
        low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
        rows.append(
            {
                by: group,
                "n": len(idx),
                "mae": float(err.loc[idx].mean()),
                "expected_mae": float(expected.loc[idx].mean()),
                "excess": float(diff.mean()),
                "excess_low": float(low),
                "excess_high": float(high),
            }
        )
    columns = [by, "n", "mae", "expected_mae", "excess", "excess_low", "excess_high"]
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values("n", ascending=False).reset_index(drop=True)


def decade_confusion(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Counts of true decade (rows) by predicted decade (columns), all 14 decades."""
    scored = _scored(frame, column)
    decades = list(range(1860, 2000, 10))
    true = pd.Categorical(decade_of(scored["year"]), categories=decades)
    pred = pd.Categorical(decade_of(scored[column]), categories=decades)
    table = pd.crosstab(true, pred, dropna=False)
    table.index.name, table.columns.name = "true decade", "predicted decade"
    return table


def collection_train_means(photos: pd.DataFrame, source: str, min_photos: int) -> pd.Series:
    """Mean label year of each ``source`` collection's train photos (>= ``min_photos``)."""
    train = photos.loc[(photos["split"] == "train") & (photos["source"] == source)]
    stats = train.groupby("collection")["year"].agg(["mean", "size"])
    return stats.loc[stats["size"] >= min_photos, "mean"]


def collection_pull(
    frame: pd.DataFrame, column: str, train_means: pd.Series, boot: BootstrapConfig
) -> dict[str, float]:
    """Does the prediction lean toward the collection's typical year, beyond the true year?

    Fits ``pred = a + b * year + c * collection_train_mean`` on test photos whose
    collection has a train mean. A model that dates content alone has ``c`` near
    0; a model that recognises the archive's style is pulled toward the
    collection's typical year (``c > 0``). The CI resamples collections (photos
    in one collection are not independent).
    """
    scored = _scored(frame, column)
    scored = scored.loc[scored["collection"].isin(train_means.index)]
    groups = scored["collection"].to_numpy()
    x = np.column_stack(
        [
            np.ones(len(scored)),
            scored["year"].to_numpy(),
            scored["collection"].map(train_means).to_numpy(),
        ]
    )
    y = scored[column].to_numpy()

    def fit(rows: np.ndarray) -> np.ndarray:
        coef, *_ = np.linalg.lstsq(x[rows], y[rows], rcond=None)
        return coef

    names = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in names}
    rng = np.random.default_rng(boot.seed)
    draws = []
    for _ in range(boot.n_resamples):
        picked = rng.choice(names, size=names.size, replace=True)
        draws.append(fit(np.concatenate([members[g] for g in picked]))[2])
    alpha = (1.0 - boot.level) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    coef = fit(np.arange(len(scored)))
    return {
        "n": len(scored),
        "collections": int(names.size),
        "coef_year": float(coef[1]),
        "coef_collection": float(coef[2]),
        "coef_collection_low": float(low),
        "coef_collection_high": float(high),
    }


def extremes(frame: pd.DataFrame, column: str, k: int) -> tuple[list[str], list[str]]:
    """Ids of the ``k`` smallest and ``k`` largest absolute errors of ``column``."""
    err = (_scored(frame, column)[column] - frame["year"]).abs().dropna()
    ordered = err.sort_values(kind="stable")
    return list(ordered.index[:k]), list(ordered.index[::-1][:k])
