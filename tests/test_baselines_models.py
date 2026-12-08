"""Tests for the baseline predictors, decoders and val-based selection."""

from __future__ import annotations

import numpy as np
import pytest

from photodate.baselines import models
from photodate.baselines.models import Features, GridRow
from photodate.config import (
    ForestGridConfig,
    KnnGridConfig,
    LogisticGridConfig,
    RidgeGridConfig,
)
from photodate.eval.metrics import summary

CLIP = (1860.0, 1999.0)


def _unit(rows: np.ndarray) -> np.ndarray:
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def _synthetic(n: int, seed: int) -> tuple[Features, np.ndarray, np.ndarray]:
    """Embeddings whose angle encodes the year, plus noise; stats track the year too."""
    rng = np.random.default_rng(seed)
    years = rng.uniform(1860, 1999, n).round(1)
    theta = (years - 1860) / 140 * np.pi / 2
    signal = np.column_stack([np.cos(theta), np.sin(theta)])
    emb = _unit(np.hstack([signal, 0.05 * rng.normal(size=(n, 4))]))
    stats = np.column_stack([years / 2000 + 0.01 * rng.normal(size=n), rng.normal(size=n)])
    decades = (np.floor(years / 10) * 10).astype(np.int64)
    return Features(emb, stats), years, decades


@pytest.fixture(scope="module")
def data() -> tuple[Features, np.ndarray, np.ndarray, Features, np.ndarray]:
    x_tr, y_tr, d_tr = _synthetic(300, 0)
    x_va, y_va, _ = _synthetic(80, 1)
    return x_tr, y_tr, d_tr, x_va, y_va


def _assert_selected_is_val_best(result: models.SweepResult, name: str, y_val: np.ndarray) -> None:
    rows = [r for r in result.rows if r.model == name]
    best = min(rows, key=lambda r: r.metrics["mae"])
    chosen = result.selected[name]
    assert chosen.params == best.params
    assert chosen.val_metrics == best.metrics == summary(chosen.val_pred, y_val)


# --- selection ----------------------------------------------------------------


def test_select_best_picks_lowest_mae_and_first_on_ties() -> None:
    rows = [GridRow("m", {"i": i}, {"mae": v}) for i, v in enumerate([5.0, 3.0, 4.0, 3.0])]
    assert models.select_best(rows) == 1
    with pytest.raises(ValueError, match="no grid rows"):
        models.select_best([])
    with pytest.raises(ValueError, match="non-finite"):
        models.select_best([GridRow("m", {}, {"mae": float("nan")})])


def test_tracker_keeps_the_val_best_predictor() -> None:
    y_val = np.array([1900.0, 1910.0])
    tracker = models._Tracker("m", y_val)
    for offset in (8.0, 1.0, 3.0, 1.0):
        pred = y_val + offset
        tracker.offer({"offset": offset}, pred, lambda x, p=pred: p)
    result = tracker.result()
    assert [r.params["offset"] for r in result.rows] == [8.0, 1.0, 3.0, 1.0]
    chosen = result.selected["m"]
    assert chosen.params == {"offset": 1.0}
    np.testing.assert_allclose(
        chosen.predictor(Features(np.ones((2, 1)), np.ones((2, 1)))), [1901, 1911]
    )


# --- decoders -----------------------------------------------------------------


def test_decoders() -> None:
    decades = np.array([1860, 1870, 1880])
    proba = np.array([[0.1, 0.2, 0.7], [0.5, 0.25, 0.25], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(models.decode_argmax(proba, decades, 4.5), [1884.5, 1864.5, 1864.5])
    np.testing.assert_allclose(
        models.decode_expected(proba, decades, 4.5),
        [0.1 * 1864.5 + 0.2 * 1874.5 + 0.7 * 1884.5, 1872.0, 1864.5],
    )
    with pytest.raises(ValueError, match="do not match"):
        models.decode_expected(proba[:, :2], decades, 4.5)


# --- KNN ----------------------------------------------------------------------


def test_knn_neighbours_match_brute_force_for_any_chunk_size() -> None:
    rng = np.random.default_rng(3)
    ref = _unit(rng.normal(size=(50, 6)))
    query = _unit(rng.normal(size=(13, 6)))
    sims_all = query @ ref.T
    expected_idx = np.argsort(-sims_all, axis=1, kind="stable")[:, :7]
    for chunk in (1, 4, 100):
        sims, idx = models.knn_neighbours(query, ref, 7, chunk)
        np.testing.assert_array_equal(idx, expected_idx)
        np.testing.assert_allclose(
            sims, np.take_along_axis(sims_all, expected_idx, axis=1), rtol=1e-5
        )
        assert (np.diff(sims, axis=1) <= 0).all()


def test_knn_neighbours_rejects_bad_k() -> None:
    ref = _unit(np.eye(3))
    with pytest.raises(ValueError, match="k=4"):
        models.knn_neighbours(ref, ref, 4, 2)
    with pytest.raises(ValueError, match="k=0"):
        models.knn_neighbours(ref, ref, 0, 2)


def test_knn_aggregate_weighting() -> None:
    sims = np.array([[0.8, 0.2, -0.5], [-0.1, -0.2, -0.3]])
    years = np.array([[1900.0, 1950.0, 1990.0], [1880.0, 1890.0, 1990.0]])
    np.testing.assert_allclose(models.knn_aggregate(sims, years, 1, "uniform"), [1900, 1880])
    np.testing.assert_allclose(
        models.knn_aggregate(sims, years, 3, "uniform"), [1946.666667, 1920.0]
    )
    # Negative similarities get weight 0; an all-zero row falls back to the mean.
    np.testing.assert_allclose(models.knn_aggregate(sims, years, 3, "similarity"), [1910.0, 1920.0])
    with pytest.raises(ValueError, match="k=4"):
        models.knn_aggregate(sims, years, 4, "uniform")


def test_knn_regressor_recovers_training_years_with_k1() -> None:
    rng = np.random.default_rng(5)
    ref = _unit(rng.normal(size=(20, 4)))
    years = np.arange(1900.0, 1920.0)
    knn = models.KnnRegressor(ref, years, 1, "uniform", chunk_size=6)
    np.testing.assert_allclose(knn.predict(ref), years)


# --- sweeps -------------------------------------------------------------------


def test_median_predicts_train_median(data: tuple) -> None:
    _, y_tr, _, x_va, y_va = data
    result = models.sweep_median(y_tr, y_va)
    chosen = result.selected[models.MEDIAN]
    np.testing.assert_allclose(chosen.predictor(x_va), np.median(y_tr))
    assert chosen.extra["median_year"] == pytest.approx(np.median(y_tr))


def test_ridge_sweep_selects_val_best(data: tuple) -> None:
    x_tr, y_tr, _, x_va, y_va = data
    cfg = RidgeGridConfig(alphas=(0.01, 1.0, 1e6))
    result = models.sweep_ridge(x_tr, y_tr, x_va, y_va, cfg=cfg, clip=CLIP)
    assert [r.params["alpha"] for r in result.rows] == [0.01, 1.0, 1e6]
    _assert_selected_is_val_best(result, models.RIDGE, y_va)
    chosen = result.selected[models.RIDGE]
    assert chosen.params["alpha"] != 1e6  # heavy shrinkage collapses to the mean
    np.testing.assert_allclose(chosen.predictor(x_va), chosen.val_pred)
    assert chosen.val_metrics["mae"] < 10.0


def test_logistic_sweep_selects_per_decoder(data: tuple) -> None:
    x_tr, _, d_tr, x_va, y_va = data
    cfg = LogisticGridConfig(cs=(0.001, 1.0), max_iter=500, tol=1e-4, decade_midpoint_offset=4.5)
    result = models.sweep_logistic(x_tr, d_tr, x_va, y_va, cfg=cfg, clip=CLIP)
    assert set(result.selected) == {models.LOGISTIC_ARGMAX, models.LOGISTIC_EXPECTED}
    assert len(result.rows) == 4
    for name in result.selected:
        _assert_selected_is_val_best(result, name, y_va)
        chosen = result.selected[name]
        np.testing.assert_allclose(chosen.predictor(x_va), chosen.val_pred)
    argmax_pred = result.selected[models.LOGISTIC_ARGMAX].val_pred
    assert set(np.unique(argmax_pred % 10)) == {4.5}


def test_knn_sweep_selects_val_best_and_drops_oversized_k(data: tuple) -> None:
    x_tr, y_tr, _, x_va, y_va = data
    cfg = KnnGridConfig(ks=(1, 10, 10_000), weightings=("uniform", "similarity"), chunk_size=16)
    result = models.sweep_knn(x_tr, y_tr, x_va, y_va, cfg=cfg, clip=CLIP)
    assert {r.params["k"] for r in result.rows} == {1, 10}
    _assert_selected_is_val_best(result, models.KNN, y_va)
    chosen = result.selected[models.KNN]
    np.testing.assert_allclose(chosen.predictor(x_va), chosen.val_pred)


def test_forest_sweep_selects_val_best(data: tuple) -> None:
    x_tr, y_tr, _, x_va, y_va = data
    cfg = ForestGridConfig(
        n_estimators=10, max_depths=(1, None), min_samples_leafs=(1, 5), max_features=1.0
    )
    result = models.sweep_forest(
        x_tr,
        y_tr,
        x_va,
        y_va,
        cfg=cfg,
        feature_names=("signal", "noise"),
        n_jobs=1,
        seed=0,
        clip=CLIP,
    )
    assert len(result.rows) == 4
    _assert_selected_is_val_best(result, models.FOREST, y_va)
    chosen = result.selected[models.FOREST]
    importances = chosen.extra["feature_importances"]
    assert importances["signal"] > importances["noise"]
    np.testing.assert_allclose(chosen.predictor(x_va), chosen.val_pred)


def test_predictions_are_clipped_to_the_label_range(data: tuple) -> None:
    x_tr, y_tr, _, x_va, y_va = data
    shifted = y_tr + 500  # train far outside the range
    cfg = RidgeGridConfig(alphas=(1.0,))
    result = models.sweep_ridge(x_tr, shifted, x_va, y_va, cfg=cfg, clip=CLIP)
    assert result.selected[models.RIDGE].val_pred.max() == CLIP[1]
    unclipped = models.sweep_ridge(x_tr, shifted, x_va, y_va, cfg=cfg, clip=None)
    assert unclipped.selected[models.RIDGE].val_pred.max() > CLIP[1]
