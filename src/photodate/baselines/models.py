"""Baseline year predictors and their validation-set hyperparameter sweeps.

Every sweep fits on the train split only, scores each grid point on the val
split with ``photodate.eval.metrics.summary`` and keeps the grid point with the
lowest val MAE (ties go to the earlier grid entry). The test split never
enters this module: a sweep returns fitted predictors that the caller applies
to test exactly once.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from photodate.config import (
    ForestGridConfig,
    KnnGridConfig,
    KnnWeighting,
    LogisticGridConfig,
    RidgeGridConfig,
)
from photodate.eval.metrics import summary

log = logging.getLogger(__name__)

SELECTION_METRIC = "mae"

# Final models, in reporting order. Each becomes a ``pred_<name>`` column.
MEDIAN = "median"
RIDGE = "clip_ridge"
LOGISTIC_ARGMAX = "clip_logistic_argmax"
LOGISTIC_EXPECTED = "clip_logistic_expected"
KNN = "clip_knn"
FOREST = "stats_rf"
MODEL_NAMES: tuple[str, ...] = (MEDIAN, RIDGE, LOGISTIC_ARGMAX, LOGISTIC_EXPECTED, KNN, FOREST)


@dataclass(frozen=True)
class Features:
    """Inputs for one split; row ``i`` of each array describes the same photo."""

    embeddings: np.ndarray  # (n, d) float32, L2-normalised CLIP image embeddings
    stats: np.ndarray  # (n, f) float64 pixel statistics

    def __post_init__(self) -> None:
        if self.embeddings.ndim != 2 or self.stats.ndim != 2:
            raise ValueError("embeddings and stats must be 2-D")
        if len(self.embeddings) != len(self.stats):
            raise ValueError(
                f"{len(self.embeddings)} embedding rows but {len(self.stats)} stats rows"
            )

    def __len__(self) -> int:
        return len(self.embeddings)


Predictor = Callable[[Features], np.ndarray]


@dataclass(frozen=True)
class GridRow:
    """One hyperparameter setting and its val metrics."""

    model: str
    params: dict[str, Any]
    metrics: dict[str, float]


@dataclass
class Selected:
    """The val-selected setting of one final model, with its fitted predictor."""

    model: str
    params: dict[str, Any]
    val_metrics: dict[str, float]
    val_pred: np.ndarray
    predictor: Predictor
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SweepResult:
    rows: list[GridRow] = field(default_factory=list)
    selected: dict[str, Selected] = field(default_factory=dict)

    def extend(self, other: SweepResult) -> None:
        self.rows.extend(other.rows)
        self.selected.update(other.selected)


Clip = tuple[float, float] | None


def _clip(pred: np.ndarray, clip: Clip) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    return pred if clip is None else np.clip(pred, clip[0], clip[1])


def select_best(rows: Sequence[GridRow], metric: str = SELECTION_METRIC) -> int:
    """Index of the row with the lowest ``metric``; the first one on ties.

    >>> rows = [GridRow("m", {"a": a}, {"mae": v}) for a, v in [(1, 3.0), (2, 2.0), (3, 2.0)]]
    >>> select_best(rows)
    1
    """
    if not rows:
        raise ValueError("no grid rows to select from")
    values = np.array([r.metrics[metric] for r in rows], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite {metric} in grid: {values.tolist()}")
    return int(np.argmin(values))


class _Tracker:
    """Records every grid point for one final model and keeps only the best fit."""

    def __init__(self, model: str, y_val: np.ndarray) -> None:
        self.model = model
        self.y_val = y_val
        self.rows: list[GridRow] = []
        self.best: Selected | None = None

    def offer(
        self,
        params: dict[str, Any],
        val_pred: np.ndarray,
        predictor: Predictor,
        extra: dict[str, Any] | None = None,
    ) -> None:
        metrics = summary(val_pred, self.y_val)
        self.rows.append(GridRow(self.model, dict(params), metrics))
        log.info("%-24s %-46s val MAE %.2f", self.model, _fmt(params), metrics["mae"])
        if select_best(self.rows) == len(self.rows) - 1:
            self.best = Selected(
                self.model, dict(params), metrics, val_pred, predictor, extra or {}
            )

    def result(self) -> SweepResult:
        if self.best is None:
            raise RuntimeError(f"{self.model}: empty grid")
        log.info(
            "%-24s selected %s (val MAE %.2f)",
            self.model,
            _fmt(self.best.params),
            self.best.val_metrics["mae"],
        )
        return SweepResult(list(self.rows), {self.model: self.best})


def _fmt(params: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items()) or "-"


# --- median year -------------------------------------------------------------


def sweep_median(y_train: np.ndarray, y_val: np.ndarray) -> SweepResult:
    """Predict the median train year for every photo (no hyperparameters)."""
    value = float(np.median(y_train))

    def predict(x: Features) -> np.ndarray:
        return np.full(len(x), value, dtype=np.float64)

    tracker = _Tracker(MEDIAN, y_val)
    tracker.offer({}, np.full(len(y_val), value), predict, {"median_year": value})
    return tracker.result()


# --- ridge on CLIP embeddings ------------------------------------------------


def sweep_ridge(
    x_train: Features,
    y_train: np.ndarray,
    x_val: Features,
    y_val: np.ndarray,
    *,
    cfg: RidgeGridConfig,
    clip: Clip,
) -> SweepResult:
    """Ridge regression on standardised embeddings -> year; alpha chosen on val."""
    tracker = _Tracker(RIDGE, y_val)
    for alpha in cfg.alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x_train.embeddings, y_train)
        predictor = _embedding_regressor(model, clip)
        tracker.offer({"alpha": alpha}, predictor(x_val), predictor)
    return tracker.result()


def _embedding_regressor(model: Pipeline, clip: Clip) -> Predictor:
    def predict(x: Features) -> np.ndarray:
        return _clip(model.predict(x.embeddings), clip)

    return predict


# --- multinomial logistic regression on CLIP embeddings -----------------------


def decode_argmax(proba: np.ndarray, decades: np.ndarray, offset: float) -> np.ndarray:
    """Year of the most probable decade: its start plus ``offset``.

    >>> decode_argmax(np.array([[0.2, 0.8], [0.6, 0.4]]), np.array([1900, 1910]), 4.5).tolist()
    [1914.5, 1904.5]
    """
    proba, decades = _check_proba(proba, decades)
    return decades[np.argmax(proba, axis=1)].astype(np.float64) + offset


def decode_expected(proba: np.ndarray, decades: np.ndarray, offset: float) -> np.ndarray:
    """Expected year: sum over decades of probability x (start + ``offset``).

    >>> decode_expected(np.array([[0.5, 0.5]]), np.array([1900, 1910]), 4.5).tolist()
    [1909.5]
    """
    proba, decades = _check_proba(proba, decades)
    return proba @ (decades.astype(np.float64) + offset)


def _check_proba(proba: np.ndarray, decades: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(proba, dtype=np.float64)
    d = np.asarray(decades)
    if p.ndim != 2 or d.ndim != 1 or p.shape[1] != d.size:
        raise ValueError(f"probabilities {p.shape} do not match {d.size} decade classes")
    return p, d


def sweep_logistic(
    x_train: Features,
    decade_train: np.ndarray,
    x_val: Features,
    y_val: np.ndarray,
    *,
    cfg: LogisticGridConfig,
    clip: Clip,
) -> SweepResult:
    """Multinomial logistic regression -> decade; C chosen on val separately per decoder."""
    trackers = {
        LOGISTIC_ARGMAX: (_Tracker(LOGISTIC_ARGMAX, y_val), decode_argmax),
        LOGISTIC_EXPECTED: (_Tracker(LOGISTIC_EXPECTED, y_val), decode_expected),
    }
    for c in cfg.cs:
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=cfg.max_iter, tol=cfg.tol)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x_train.embeddings, decade_train)
        n_iter = int(np.max(model[-1].n_iter_))
        if n_iter >= cfg.max_iter:
            log.warning("logistic C=%g did not converge in %d iterations", c, cfg.max_iter)
        for tracker, decoder in trackers.values():
            predictor = _logistic_predictor(model, decoder, cfg.decade_midpoint_offset, clip)
            tracker.offer({"C": c}, predictor(x_val), predictor, {"n_iter": n_iter})
    result = SweepResult()
    for tracker, _ in trackers.values():
        result.extend(tracker.result())
    return result


def _logistic_predictor(
    model: Pipeline,
    decoder: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    offset: float,
    clip: Clip,
) -> Predictor:
    decades = np.asarray(model.classes_)

    def predict(x: Features) -> np.ndarray:
        return _clip(decoder(model.predict_proba(x.embeddings), decades, offset), clip)

    return predict


# --- k nearest neighbours by cosine similarity --------------------------------


def knn_neighbours(
    query: np.ndarray, reference: np.ndarray, k: int, chunk_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` most similar reference rows per query row, most similar first.

    Rows are assumed L2-normalised, so the dot product is the cosine. Returns
    ``(similarities, indices)``, both of shape ``(len(query), k)``.
    """
    q = np.asarray(query, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    if q.ndim != 2 or ref.ndim != 2 or q.shape[1] != ref.shape[1]:
        raise ValueError(f"incompatible shapes: query {q.shape}, reference {ref.shape}")
    if not 1 <= k <= len(ref):
        raise ValueError(f"k={k} must be in [1, {len(ref)}]")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    sims = np.empty((len(q), k), dtype=np.float32)
    idx = np.empty((len(q), k), dtype=np.int64)
    for start in range(0, len(q), chunk_size):
        block = q[start : start + chunk_size] @ ref.T
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-top_sims, axis=1, kind="stable")
        sims[start : start + len(block)] = np.take_along_axis(top_sims, order, axis=1)
        idx[start : start + len(block)] = np.take_along_axis(top, order, axis=1)
    return sims, idx


def knn_aggregate(
    sims: np.ndarray, neighbour_years: np.ndarray, k: int, weighting: KnnWeighting
) -> np.ndarray:
    """Mean year of the first ``k`` neighbours (columns sorted most similar first).

    ``similarity`` weights each neighbour by its cosine clipped at 0; a row
    whose weights are all 0 falls back to the plain mean.

    >>> s = np.array([[0.9, 0.1]])
    >>> y = np.array([[1900.0, 1950.0]])
    >>> knn_aggregate(s, y, 2, "uniform").tolist(), knn_aggregate(s, y, 2, "similarity").tolist()
    ([1925.0], [1905.0])
    """
    if not 1 <= k <= sims.shape[1] or sims.shape != neighbour_years.shape:
        raise ValueError(f"k={k} incompatible with neighbour arrays {sims.shape}")
    years = np.asarray(neighbour_years[:, :k], dtype=np.float64)
    if weighting == "uniform":
        return years.mean(axis=1)
    if weighting == "similarity":
        w = np.clip(np.asarray(sims[:, :k], dtype=np.float64), 0.0, None)
        total = w.sum(axis=1)
        safe = np.where(total > 0, total, 1.0)
        weighted = (w * years).sum(axis=1) / safe
        return np.where(total > 0, weighted, years.mean(axis=1))
    raise ValueError(f"unknown weighting {weighting!r}")


class KnnRegressor:
    """Cosine KNN over fixed reference embeddings and years."""

    def __init__(
        self,
        reference: np.ndarray,
        years: np.ndarray,
        k: int,
        weighting: KnnWeighting,
        chunk_size: int,
    ) -> None:
        if len(reference) != len(years):
            raise ValueError("reference and years differ in length")
        self.reference = reference
        self.years = np.asarray(years, dtype=np.float64)
        self.k = k
        self.weighting: KnnWeighting = weighting
        self.chunk_size = chunk_size

    def predict(self, query: np.ndarray) -> np.ndarray:
        sims, idx = knn_neighbours(query, self.reference, self.k, self.chunk_size)
        return knn_aggregate(sims, self.years[idx], self.k, self.weighting)


def sweep_knn(
    x_train: Features,
    y_train: np.ndarray,
    x_val: Features,
    y_val: np.ndarray,
    *,
    cfg: KnnGridConfig,
    clip: Clip,
) -> SweepResult:
    """Cosine KNN on embeddings; k and weighting chosen on val.

    The neighbours of every val photo are found once, for the largest k, and
    reused for every grid point.
    """
    ks = [k for k in cfg.ks if k <= len(y_train)]
    if len(ks) < len(cfg.ks):
        log.warning("dropping knn.ks above the %d train photos", len(y_train))
    sims, idx = knn_neighbours(x_val.embeddings, x_train.embeddings, max(ks), cfg.chunk_size)
    neighbour_years = np.asarray(y_train, dtype=np.float64)[idx]
    tracker = _Tracker(KNN, y_val)
    for k in ks:
        for weighting in cfg.weightings:
            knn = KnnRegressor(x_train.embeddings, y_train, k, weighting, cfg.chunk_size)
            val_pred = _clip(knn_aggregate(sims, neighbour_years, k, weighting), clip)
            tracker.offer({"k": k, "weighting": weighting}, val_pred, _knn_predictor(knn, clip))
    return tracker.result()


def _knn_predictor(knn: KnnRegressor, clip: Clip) -> Predictor:
    def predict(x: Features) -> np.ndarray:
        return _clip(knn.predict(x.embeddings), clip)

    return predict


# --- random forest on pixel statistics ----------------------------------------


def sweep_forest(
    x_train: Features,
    y_train: np.ndarray,
    x_val: Features,
    y_val: np.ndarray,
    *,
    cfg: ForestGridConfig,
    feature_names: Sequence[str],
    n_jobs: int,
    seed: int,
    clip: Clip,
) -> SweepResult:
    """Random-forest regression on pixel statistics; depth and leaf size chosen on val."""
    if x_train.stats.shape[1] != len(feature_names):
        raise ValueError("feature_names do not match the stats columns")
    tracker = _Tracker(FOREST, y_val)
    for max_depth in cfg.max_depths:
        for min_samples_leaf in cfg.min_samples_leafs:
            forest = RandomForestRegressor(
                n_estimators=cfg.n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=cfg.max_features,
                n_jobs=n_jobs,
                random_state=seed,
            )
            forest.fit(x_train.stats, y_train)
            predictor = _forest_predictor(forest, clip)
            importances = dict(
                zip(feature_names, map(float, forest.feature_importances_), strict=True)
            )
            tracker.offer(
                {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf},
                predictor(x_val),
                predictor,
                {"feature_importances": importances},
            )
    return tracker.result()


def _forest_predictor(forest: RandomForestRegressor, clip: Clip) -> Predictor:
    def predict(x: Features) -> np.ndarray:
        return _clip(forest.predict(x.stats), clip)

    return predict
