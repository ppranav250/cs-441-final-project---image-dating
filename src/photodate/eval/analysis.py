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
from scipy import stats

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
        if table.index.has_duplicates:
            raise ValueError(f"{name}: duplicate ids in {src.path}")
        unknown = table.index.difference(frame.index)
        if len(unknown):
            raise ValueError(f"{name}: {len(unknown)} ids are not test photos, e.g. {unknown[0]}")
        missing = frame.index.difference(table.index)
        if len(missing) and not src.partial:
            raise ValueError(f"{name}: {len(missing)} test photos have no prediction")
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
    """``metric`` of each column within each value of ``by``.

    ``n`` is the group size; ``n_<column>`` is added for a column that predicted
    only part of a group (e.g. the human baseline).
    """
    score = PER_PHOTO[metric]
    out = pd.DataFrame({"n": frame.groupby(by).size()})
    for column in columns:
        scored = _scored(frame, column)
        per_photo = pd.Series(
            score(scored[column].to_numpy(), scored["year"].to_numpy()), index=scored.index
        )
        grouped = per_photo.groupby(scored[by])
        out[column] = grouped.mean()
        counts = grouped.size().reindex(out.index, fill_value=0)
        if not counts.equals(out["n"]):
            out[f"n_{column}"] = counts
    return out


_DECADES = np.arange(1860, 2000, 10)


def _decade_sums(err: np.ndarray, decade: np.ndarray, units: np.ndarray) -> tuple[Any, Any]:
    """Per resampling unit: summed error and photo count in each decade (units x 14)."""
    names, unit_idx = np.unique(units, return_inverse=True)
    dec_idx = np.searchsorted(_DECADES, decade)
    sums = np.zeros((names.size, _DECADES.size))
    counts = np.zeros((names.size, _DECADES.size))
    np.add.at(sums, (unit_idx, dec_idx), err)
    np.add.at(counts, (unit_idx, dec_idx), 1.0)
    return sums, counts


def _excess(
    g_sums: np.ndarray, g_counts: np.ndarray, r_sums: np.ndarray, r_counts: np.ndarray
) -> np.ndarray:
    """Group MAE minus the MAE the reference's decade means predict, per weight row.

    Decades missing from the reference (in a resample) are left out of both terms.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        ref_mean = r_sums / r_counts
        valid = np.isfinite(ref_mean) & (g_counts > 0)
        n = np.where(valid, g_counts, 0.0).sum(axis=-1)
        observed = np.where(valid, g_sums, 0.0).sum(axis=-1) / n
        expected = np.where(valid, g_counts * np.nan_to_num(ref_mean), 0.0).sum(axis=-1) / n
    return np.asarray(observed - expected)


def decade_adjusted(
    frame: pd.DataFrame,
    column: str,
    by: str,
    boot: BootstrapConfig,
    *,
    min_n: int = 1,
    cluster: str | None = None,
    errors: bool = False,
) -> pd.DataFrame:
    """Observed MAE per group against the MAE its decade mix predicts from the other photos.

    Each photo's expectation is the mean absolute error of the photos *outside*
    its group in the same decade, so a group made of hard decades is not mistaken
    for a hard source or collection, and a large group does not set its own
    baseline. The bootstrap resamples the group and the reference jointly; with
    ``cluster`` (e.g. ``"collection"``) the reference, and a group spanning
    several clusters, are resampled by cluster rather than by photo, because
    photos from one archive are not independent. Intervals are per group, not
    corrected for multiple comparisons. With ``errors``, ``column`` already holds
    each photo's absolute error (e.g. averaged over training seeds).
    """
    scored = _scored(frame, column)
    err = (scored[column] if errors else (scored[column] - scored["year"]).abs()).to_numpy()
    decade = scored["decade"].to_numpy()
    photo_units = scored.index.to_numpy()
    cluster_units = scored[cluster].to_numpy() if cluster else photo_units
    groups = scored[by].to_numpy()
    rng = np.random.default_rng(boot.seed)
    alpha = (1.0 - boot.level) / 2.0
    rows = []
    for group in pd.unique(groups):
        inside = groups == group
        if inside.sum() < min_n:
            continue
        g_units = cluster_units[inside]
        if np.unique(g_units).size < 2:  # one cluster: resample its photos
            g_units = photo_units[inside]
        g_sums, g_counts = _decade_sums(err[inside], decade[inside], g_units)
        r_sums, r_counts = _decade_sums(err[~inside], decade[~inside], cluster_units[~inside])
        point = _excess(g_sums.sum(0), g_counts.sum(0), r_sums.sum(0), r_counts.sum(0))
        ref_mae = _excess(g_sums.sum(0), g_counts.sum(0), np.zeros(14), np.ones(14))
        w_g = rng.multinomial(len(g_sums), np.full(len(g_sums), 1 / len(g_sums)), boot.n_resamples)
        w_r = rng.multinomial(len(r_sums), np.full(len(r_sums), 1 / len(r_sums)), boot.n_resamples)
        draws = _excess(w_g @ g_sums, w_g @ g_counts, w_r @ r_sums, w_r @ r_counts)
        low, high = np.nanquantile(draws, [alpha, 1.0 - alpha])
        rows.append(
            {
                by: group,
                "n": int(inside.sum()),
                "mae": float(ref_mae),
                "expected_mae": float(ref_mae - point),
                "excess": float(point),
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
    frame: pd.DataFrame, column: str, train_means: pd.Series, level: float
) -> dict[str, float]:
    """Does the prediction lean toward the collection's typical year, beyond the true year?

    Fits ``pred = b * year + c * collection_train_mean + decade fixed effects`` on
    test photos whose collection has a train mean. A model that dates content
    alone has ``c`` near 0; ``c > 0`` means predictions lean toward what the
    collection usually holds. That covers archive recognition but also real era
    cues shared within an archive (process, print format), which this cannot
    separate. The interval is a leave-one-collection-out (cluster jackknife)
    t-interval with ``collections - 1`` degrees of freedom; ``loo_min`` and
    ``loo_max`` show how far one collection moves ``c``.
    """
    scored = _scored(frame, column)
    scored = scored.loc[scored["collection"].isin(train_means.index)]
    decades = pd.get_dummies(scored["decade"], dtype=float).to_numpy()
    x = np.column_stack(
        [scored["year"].to_numpy(), scored["collection"].map(train_means).to_numpy(), decades]
    )
    y = scored[column].to_numpy()
    groups = scored["collection"].to_numpy()

    def fit(keep: np.ndarray) -> float:
        coef, *_ = np.linalg.lstsq(x[keep], y[keep], rcond=None)
        return float(coef[1])

    names = np.unique(groups)
    c = fit(np.ones(len(y), dtype=bool))
    loo = np.array([fit(groups != g) for g in names])
    g = names.size
    se = float(np.sqrt((g - 1) / g * np.sum((loo - loo.mean()) ** 2)))
    half = float(stats.t.ppf(0.5 + level / 2, g - 1)) * se
    return {
        "n": len(scored),
        "collections": int(g),
        "coef_collection": c,
        "low": c - half,
        "high": c + half,
        "loo_min": float(loo.min()),
        "loo_max": float(loo.max()),
    }


def extremes(frame: pd.DataFrame, column: str, k: int) -> tuple[list[str], list[str]]:
    """Ids of the ``k`` smallest and ``k`` largest absolute errors of ``column``."""
    err = (_scored(frame, column)[column] - frame["year"]).abs().dropna()
    ordered = err.sort_values(kind="stable")
    return list(ordered.index[:k]), list(ordered.index[::-1][:k])


def run_table(cfg: AnalysisConfig, runs: pd.DataFrame, study_seed: int) -> pd.DataFrame:
    """The extra runs (``base, seed, fold, run_id``) plus each base run itself.

    A base run is the configured model of that name, trained with the study seed
    on all of train; its run id is its prediction file's name.
    """
    unknown = set(runs["base"]) - set(cfg.models)
    if unknown:
        raise ValueError(f"runs of unknown base models {sorted(unknown)}")
    bases = pd.DataFrame(
        [
            {"base": b, "seed": study_seed, "fold": pd.NA, "run_id": Path(cfg.models[b].path).stem}
            for b in pd.unique(runs["base"])
        ]
    )
    table = pd.concat([bases, runs[["base", "seed", "fold", "run_id"]]], ignore_index=True)
    if table["run_id"].duplicated().any():
        raise ValueError("a run id appears twice")
    return table.astype({"seed": int, "fold": "Int64"})


def load_run_predictions(
    frame: pd.DataFrame, runs: pd.DataFrame, cfg: AnalysisConfig, results_dir: Path = RESULTS_DIR
) -> pd.DataFrame:
    """Test predictions of every run in ``runs``, one column per run id (rows: test ids).

    Each run is read with its base model's prediction column and must cover
    exactly the test photos with the metadata's label years.
    """
    preds = pd.DataFrame(index=frame.index)
    for run in runs.itertuples():
        src = cfg.models[str(run.base)]
        path = results_dir / Path(src.path).parent / f"{run.run_id}.csv"
        table = pd.read_csv(path).set_index("id")
        if table.index.has_duplicates or set(table.index) != set(frame.index):
            raise ValueError(f"{run.run_id}: predictions do not cover the test photos exactly")
        if not np.allclose(table.loc[frame.index, "year"].to_numpy(), frame["year"].to_numpy()):
            raise ValueError(f"{run.run_id}: label years disagree with metadata/photos.csv")
        preds[str(run.run_id)] = table.loc[frame.index, src.column].to_numpy()
    return preds


def seed_spread(frame: pd.DataFrame, preds: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Test metrics of each run trained on all of train: one row per base model and seed."""
    rows = []
    for run in runs[runs["fold"].isna()].itertuples():
        stats_ = summary(preds[run.run_id].to_numpy(), frame["year"].to_numpy())
        rows.append({"base": run.base, "seed": run.seed, "run_id": run.run_id, **stats_})
    return pd.DataFrame(rows).sort_values(["base", "seed"]).reset_index(drop=True)


def seed_summary(spread: pd.DataFrame, a: str, b: str, level: float) -> pd.DataFrame:
    """Mean, sd and range of each test metric over seeds, and ``a`` minus ``b`` in MAE.

    The difference interval is Welch's t over seeds: it covers training-seed
    variation, not test-photo sampling (the paired bootstrap covers that).
    """
    metrics_ = ["mae", "within10", "decade_acc"]
    out = spread.groupby("base")[metrics_].agg(["mean", "std", "min", "max"])
    out.columns = ["_".join(map(str, pair)) for pair in out.columns]
    out.insert(0, "seeds", spread.groupby("base").size())
    x = spread.loc[spread["base"] == a, "mae"].to_numpy()
    y = spread.loc[spread["base"] == b, "mae"].to_numpy()
    res = stats.ttest_ind(x, y, equal_var=False)
    ci = res.confidence_interval(level)
    out["mae_diff_vs_" + b] = np.where(out.index == a, x.mean() - y.mean(), np.nan)
    out["diff_low"] = np.where(out.index == a, ci.low, np.nan)
    out["diff_high"] = np.where(out.index == a, ci.high, np.nan)
    out["p_value"] = np.where(out.index == a, res.pvalue, np.nan)
    return out.reset_index()


def holdout_errors(
    frame: pd.DataFrame, preds: pd.DataFrame, runs: pd.DataFrame, folds: pd.Series, source: str
) -> pd.DataFrame:
    """Each test photo's absolute error, averaged over seeds, from three kinds of run.

    ``err_unseen``: models trained without the photo's archive fold; ``err_seen``:
    models trained without the other fold, so with the photo's archive but as
    much data; ``err_full``: the same configuration trained on all of train.
    Photos from other sources are in every model's training sources, so their
    unseen and seen errors are both the mean over all held-out runs.
    """
    held = runs[runs["fold"].notna()]
    if held.empty or (held["base"] != held["base"].iloc[0]).any():
        raise ValueError("held-out runs must exist and share one base model")
    n_folds = int(folds.max()) + 1
    if set(held["fold"]) != set(range(n_folds)):
        raise ValueError("every fold needs held-out runs")
    full = runs[runs["fold"].isna() & (runs["base"] == held["base"].iloc[0])]
    err = preds.sub(frame["year"], axis=0).abs()
    out = frame[["source", "collection", "decade", "year"]].copy()
    in_source = out["source"].eq(source)
    out["fold"] = out["collection"].map(folds).where(in_source).astype("Int64")
    if out.loc[in_source, "fold"].isna().any():
        raise ValueError(f"some {source} test photos have no archive fold")
    by_fold = {f: err[held.loc[held["fold"] == f, "run_id"]].mean(axis=1) for f in range(n_folds)}
    everything = err[held["run_id"]].mean(axis=1)
    unseen = everything.copy()
    seen = everything.copy()
    for f in range(n_folds):
        rows = out["fold"].eq(f).fillna(False)
        unseen[rows] = by_fold[f][rows]
        others = [by_fold[g] for g in range(n_folds) if g != f]
        seen[rows] = pd.concat(others, axis=1).mean(axis=1)[rows]
    out["err_unseen"], out["err_seen"] = unseen, seen
    out["err_full"] = err[full["run_id"]].mean(axis=1)
    return out


def cluster_mean_diff(
    a: pd.Series, b: pd.Series, clusters: pd.Series, boot: BootstrapConfig
) -> tuple[float, float, float]:
    """Mean of ``a - b`` with a bootstrap interval that resamples whole clusters."""
    diff = (a - b).to_numpy()
    names, idx = np.unique(clusters.to_numpy(), return_inverse=True)
    sums = np.bincount(idx, weights=diff, minlength=names.size)
    counts = np.bincount(idx, minlength=names.size).astype(float)
    rng = np.random.default_rng(boot.seed)
    w = rng.multinomial(names.size, np.full(names.size, 1 / names.size), boot.n_resamples)
    draws = (w @ sums) / (w @ counts)
    alpha = (1.0 - boot.level) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(diff.mean()), float(low), float(high)
