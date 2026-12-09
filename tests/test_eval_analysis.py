from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photodate.config import AnalysisConfig, BootstrapConfig
from photodate.eval import analysis as A

BOOT = BootstrapConfig(n_resamples=300, level=0.95, seed=0)


def _photos(n_test: int = 280, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for split, n in (("train", 600), ("test", n_test)):
        for i in range(n):
            coll = f"c{i % 6}"
            year = float(1860 + (i * 7 + {"train": 0, "test": 3}[split]) % 140)
            if coll == "c0":  # a narrow-era collection
                year = float(1900 + rng.integers(0, 5))
            rows.append(
                {
                    "id": f"{split}_{i}",
                    "split": split,
                    "source": "loc" if i % 2 == 0 else "wikimedia",
                    "collection": coll,
                    "year": year,
                    "decade": int(year // 10 * 10),
                }
            )
    return pd.DataFrame(rows)


def _cfg(models: dict[str, dict[str, str]], **extra: object) -> AnalysisConfig:
    base: dict[str, object] = {
        "bootstrap": BOOT.model_dump(),
        "models": models,
        "grayscale": {},
        "reference": next(iter(models)),
        "comparisons": list(models)[1:],
        "collections": {"min_test_photos": 5, "min_train_photos": 5},
        "gallery": {"per_side": 2, "rights_prefixes": ["Public domain"]},
        "ocr": {
            "min_year": 1850,
            "max_year": 2005,
            "upscales": [2],
            "min_confidence": 0.3,
            "match_tolerance_years": 2,
        },
    }
    base.update(extra)
    return AnalysisConfig.model_validate(base)


@pytest.fixture
def setup(tmp_path: Path) -> tuple[AnalysisConfig, pd.DataFrame, pd.DataFrame]:
    photos = _photos()
    test = photos[photos["split"] == "test"]
    rng = np.random.default_rng(1)
    pd.DataFrame(
        {
            "id": test["id"],
            "year": test["year"],
            "pred_a": test["year"] + rng.normal(0, 5, len(test)),
            "pred_a_gray": test["year"] + rng.normal(0, 9, len(test)),
            "pred_b": test["year"] + rng.normal(0, 12, len(test)),
        }
    ).to_csv(tmp_path / "preds.csv", index=False)
    sample = test.iloc[::10]
    pd.DataFrame({"photo_id": sample["id"], "guess_year": sample["year"] + 20}).to_csv(
        tmp_path / "guesses.csv", index=False
    )
    cfg = _cfg(
        {
            "a": {"path": "preds.csv", "column": "pred_a", "label": "Model A"},
            "b": {"path": "preds.csv", "column": "pred_b", "label": "Model B"},
            "human": {
                "path": "guesses.csv",
                "column": "guess_year",
                "id_column": "photo_id",
                "label": "Human",
                "partial": True,
            },
        },
        grayscale={"a": "pred_a_gray"},
    )
    return cfg, photos, A.load_test_frame(cfg, photos, tmp_path)


def test_load_test_frame(setup: tuple[AnalysisConfig, pd.DataFrame, pd.DataFrame]) -> None:
    _, photos, frame = setup
    assert len(frame) == (photos["split"] == "test").sum()
    assert {"a", "b", "human", A.gray("a")} <= set(frame.columns)
    assert frame["human"].notna().sum() == 28
    assert frame["a"].notna().all()


def test_load_rejects_unknown_ids_and_wrong_labels(tmp_path: Path) -> None:
    photos = _photos()
    cfg = _cfg({"a": {"path": "p.csv", "column": "pred", "label": "A", "partial": True}})
    pd.DataFrame({"id": ["nope"], "pred": [1900.0]}).to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(ValueError, match="not test photos"):
        A.load_test_frame(cfg, photos, tmp_path)
    pd.DataFrame({"id": ["test_0"], "year": [1700.0], "pred": [1900.0]}).to_csv(
        tmp_path / "p.csv", index=False
    )
    with pytest.raises(ValueError, match="disagree"):
        A.load_test_frame(cfg, photos, tmp_path)
    pd.DataFrame({"id": ["test_0", "test_0"], "pred": [1900.0, 1901.0]}).to_csv(
        tmp_path / "p.csv", index=False
    )
    with pytest.raises(ValueError, match="duplicate"):
        A.load_test_frame(cfg, photos, tmp_path)


def test_load_requires_full_coverage_unless_partial(tmp_path: Path) -> None:
    photos = _photos()
    pd.DataFrame({"id": ["test_0"], "pred": [1900.0]}).to_csv(tmp_path / "p.csv", index=False)
    full = _cfg({"a": {"path": "p.csv", "column": "pred", "label": "A"}})
    with pytest.raises(ValueError, match="no prediction"):
        A.load_test_frame(full, photos, tmp_path)
    part = _cfg({"a": {"path": "p.csv", "column": "pred", "label": "A", "partial": True}})
    assert A.load_test_frame(part, photos, tmp_path)["a"].notna().sum() == 1


def test_config_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        _cfg({"a": {"path": "p", "column": "c", "label": "A"}}, comparisons=["zzz"])


def test_metrics_and_paired_tables(
    setup: tuple[AnalysisConfig, pd.DataFrame, pd.DataFrame],
) -> None:
    cfg, _, frame = setup
    table = A.metrics_table(frame, ["a", "human"], {"a": "Model A"}, BOOT)
    assert table.loc[0, "label"] == "Model A"
    assert table.loc[1, "n"] == 28
    assert table.loc[1, "mae"] == pytest.approx(20.0)
    assert (table["mae_low"] <= table["mae"]).all()

    paired = A.paired_table(frame, cfg.reference, cfg.comparisons, BOOT)
    assert len(paired) == 4  # 2 comparisons x 2 metrics
    human = paired.query("comparison == 'human' and metric == 'mae'").iloc[0]
    assert human["n"] == 28
    assert human["diff"] < 0
    assert (paired["p_holm"] >= paired["p"]).all()


def test_grouped_metric(setup: tuple[AnalysisConfig, pd.DataFrame, pd.DataFrame]) -> None:
    _, _, frame = setup
    grouped = A.grouped_metric(frame, ["a", "human"], "source")
    assert grouped["n"].sum() == len(frame)
    assert "n_a" not in grouped.columns  # full coverage: no separate count
    assert grouped["n_human"].sum() == 28
    overall = (frame["a"] - frame["year"]).abs().mean()
    weighted = (grouped["a"] * grouped["n"]).sum() / grouped["n"].sum()
    assert weighted == pytest.approx(overall)


def _two_groups(shift: float) -> pd.DataFrame:
    """Groups g1/g2 with the same decade mix; g1's errors are g2's plus ``shift``."""
    rng = np.random.default_rng(3)
    rows = []
    for i in range(280):
        decade = 1860 + 10 * (i % 14)
        err = float(rng.uniform(0, 20))
        for group, extra in (("g1", shift), ("g2", 0.0)):
            rows.append(
                {
                    "id": f"{group}_{i}",
                    "year": decade + 5.0,
                    "decade": decade,
                    "group": group,
                    "collection": f"{group}_c{i % 7}",
                    "pred": decade + 5.0 + err + extra,
                }
            )
    return pd.DataFrame(rows).set_index("id")


@pytest.mark.parametrize("cluster", [None, "collection"])
def test_decade_adjusted_uses_other_photos_as_reference(cluster: str | None) -> None:
    table = A.decade_adjusted(_two_groups(3.0), "pred", "group", BOOT, cluster=cluster)
    rows = table.set_index("group")
    assert rows.loc["g1", "excess"] == pytest.approx(3.0)
    assert rows.loc["g2", "excess"] == pytest.approx(-3.0)
    assert rows.loc["g1", "expected_mae"] == pytest.approx(rows.loc["g2", "mae"])
    assert rows.loc["g1", "excess_low"] < 3.0 < rows.loc["g1", "excess_high"]
    same = A.decade_adjusted(_two_groups(0.0), "pred", "group", BOOT, cluster=cluster)
    assert same["excess"].abs().max() == pytest.approx(0.0, abs=1e-9)
    assert A.decade_adjusted(_two_groups(0.0), "pred", "group", BOOT, min_n=10_000).empty


def test_decade_confusion(setup: tuple[AnalysisConfig, pd.DataFrame, pd.DataFrame]) -> None:
    _, _, frame = setup
    table = A.decade_confusion(frame, "a")
    assert table.shape == (14, 14)
    assert table.to_numpy().sum() == len(frame)


def test_collection_pull_recovers_known_coefficient() -> None:
    photos = _photos(n_test=600)
    means = A.collection_train_means(photos, "loc", 5)
    assert set(means.index) == {"c0", "c2", "c4"}  # loc rows have even i
    frame = photos[photos["split"] == "test"].set_index("id")
    coll = frame["collection"].map(means)
    frame = frame.assign(honest=frame["year"], pulled=0.6 * frame["year"] + 0.4 * coll)
    honest = A.collection_pull(frame, "honest", means, 0.95)
    pulled = A.collection_pull(frame, "pulled", means, 0.95)
    assert honest["coef_collection"] == pytest.approx(0.0, abs=1e-6)
    assert pulled["coef_collection"] == pytest.approx(0.4, abs=1e-6)
    assert pulled["low"] <= pulled["coef_collection"] <= pulled["high"]
    assert pulled["loo_min"] <= pulled["loo_max"]
    assert honest["collections"] == 3


def test_collection_pull_interval_is_calibrated_under_the_null() -> None:
    """A predictor that never sees collections: the interval covers 0 about 95% of the time."""
    rng = np.random.default_rng(11)
    rows = []
    for c in range(30):
        centre = rng.uniform(1870, 1990)
        for _ in range(int(rng.integers(3, 25))):
            year = float(np.clip(centre + rng.normal(0, 8), 1860, 1999))
            rows.append({"collection": f"c{c}", "year": year, "decade": int(year // 10 * 10)})
    frame = pd.DataFrame(rows)
    means = frame.groupby("collection")["year"].mean()
    misses = 0
    trials = 150
    for _ in range(trials):
        pred = 1930 + 0.8 * (frame["year"] + rng.normal(0, 12, len(frame)) - 1930)
        r = A.collection_pull(frame.assign(pred=pred), "pred", means, 0.95)
        misses += not r["low"] <= 0 <= r["high"]
    assert misses / trials <= 0.10


def test_extremes(setup: tuple[AnalysisConfig, pd.DataFrame, pd.DataFrame]) -> None:
    _, _, frame = setup
    best, worst = A.extremes(frame, "a", 3)
    err = (frame["a"] - frame["year"]).abs()
    assert err[best].max() <= err.drop(best).min()
    assert err[worst].min() >= err.drop(worst).max()
    assert A.extremes(frame, "human", 2)[0][0] in frame.index[frame["human"].notna()]


# Seed spread and held-out archives

FOLDS = pd.Series({"c0": 0, "c2": 0, "c4": 0, "c1": 1, "c3": 1, "c5": 1}, name="fold")


def _write(tmp: Path, test: pd.DataFrame, run_id: str, noise: np.ndarray) -> None:
    d = tmp / "ft"
    d.mkdir(exist_ok=True)
    pd.DataFrame(
        {"id": test.index, "year": test["year"], "pred_expected": test["year"] + noise}
    ).to_csv(d / f"{run_id}.csv", index=False)


@pytest.fixture
def world(tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object]:
    photos = _photos()
    photos["source"] = "loc"  # every collection belongs to a fold
    test = photos[photos["split"] == "test"].set_index("id")
    rng = np.random.default_rng(3)
    n = len(test)
    cfg = _cfg(
        {
            "sel": {"path": "ft/sel.csv", "column": "pred_expected", "label": "S"},
            "full": {"path": "ft/full.csv", "column": "pred_expected", "label": "F"},
        }
    )
    _write(tmp_path, test, "sel", rng.normal(0, 4, n))
    _write(tmp_path, test, "full", rng.normal(0, 6, n))
    rows = []
    for seed in (1, 2):
        _write(tmp_path, test, f"sel-s{seed}", rng.normal(0, 4, n))
        _write(tmp_path, test, f"full-s{seed}", rng.normal(0, 6, n))
        rows += [{"base": "sel", "seed": seed, "fold": pd.NA, "run_id": f"sel-s{seed}"}]
        rows += [{"base": "full", "seed": seed, "fold": pd.NA, "run_id": f"full-s{seed}"}]
    fold = test["collection"].map(FOLDS).to_numpy()
    for seed in (0, 1, 2):
        for f in (0, 1):
            # 3 years worse on the left-out fold's photos, otherwise like "sel"
            noise = rng.normal(0, 4, n) + np.where(fold == f, 3.0, 0.0) * rng.choice([-1, 1], n)
            run_id = f"sel-s{seed}-ho{f}"
            _write(tmp_path, test, run_id, noise)
            rows.append({"base": "sel", "seed": seed, "fold": f, "run_id": run_id})
    runs = A.run_table(cfg, pd.DataFrame(rows), study_seed=0)
    preds = A.load_run_predictions(test, runs, cfg, tmp_path)
    return test, runs, preds, cfg


def test_run_table_adds_base_runs(world: tuple) -> None:  # type: ignore[type-arg]
    _, runs, preds, _ = world
    assert list(runs["run_id"][:2]) == ["sel", "full"]
    assert runs["fold"].notna().sum() == 6 and preds.shape[1] == len(runs)


def test_load_run_predictions_rejects_missing_photos(world: tuple, tmp_path: Path) -> None:  # type: ignore[type-arg]
    test, runs, _, cfg = world
    table = pd.read_csv(tmp_path / "ft" / "sel.csv").iloc[1:]
    table.to_csv(tmp_path / "ft" / "sel.csv", index=False)
    with pytest.raises(ValueError, match="cover"):
        A.load_run_predictions(test, runs, cfg, tmp_path)


def test_seed_spread_and_summary(world: tuple) -> None:  # type: ignore[type-arg]
    test, runs, preds, _ = world
    spread = A.seed_spread(test, preds, runs)
    assert len(spread) == 6 and set(spread["seed"]) == {0, 1, 2}
    out = A.seed_summary(spread, "sel", "full", 0.95).set_index("base")
    assert out.loc["sel", "seeds"] == 3
    assert out.loc["sel", "mae_diff_vs_full"] < 0  # sd 4 beats sd 6
    assert (
        out.loc["sel", "diff_low"]
        < out.loc["sel", "mae_diff_vs_full"]
        < out.loc["sel", "diff_high"]
    )
    assert np.isnan(out.loc["full", "p_value"])


def test_holdout_errors_assign_unseen_and_seen_models(world: tuple) -> None:  # type: ignore[type-arg]
    test, runs, preds, _ = world
    errs = A.holdout_errors(test, preds, runs, FOLDS, "loc")
    photo = errs.index[0]
    f = int(errs.loc[photo, "fold"])
    year = test.loc[photo, "year"]
    unseen = np.mean([abs(preds.loc[photo, f"sel-s{s}-ho{f}"] - year) for s in (0, 1, 2)])
    seen = np.mean([abs(preds.loc[photo, f"sel-s{s}-ho{1 - f}"] - year) for s in (0, 1, 2)])
    full = np.mean([abs(preds.loc[photo, r] - year) for r in ("sel", "sel-s1", "sel-s2")])
    assert errs.loc[photo, ["err_unseen", "err_seen", "err_full"]].tolist() == pytest.approx(
        [unseen, seen, full]
    )
    diff, low, high = A.cluster_mean_diff(
        errs["err_unseen"], errs["err_seen"], errs["collection"], BOOT
    )
    assert 0 < low < diff < high  # the planted penalty (about 0.9 years of MAE)


def test_holdout_errors_needs_every_fold(world: tuple) -> None:  # type: ignore[type-arg]
    test, runs, preds, _ = world
    with pytest.raises(ValueError, match="every fold"):
        A.holdout_errors(test, preds, runs[runs["fold"].ne(1).fillna(True)], FOLDS, "loc")


def test_decade_adjusted_accepts_errors(world: tuple) -> None:  # type: ignore[type-arg]
    test, _, preds, _ = world
    frame = test.assign(pred=preds["sel"], err=(preds["sel"] - test["year"]).abs())
    by_pred = A.decade_adjusted(frame, "pred", "collection", BOOT)
    by_err = A.decade_adjusted(frame, "err", "collection", BOOT, errors=True)
    pd.testing.assert_frame_equal(by_pred, by_err)
