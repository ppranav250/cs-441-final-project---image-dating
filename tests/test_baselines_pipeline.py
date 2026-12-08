"""End-to-end tests for the baselines pipeline on a tiny synthetic dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from photodate import paths
from photodate.baselines import models, pipeline
from photodate.baselines.image_stats import FEATURES
from photodate.config import BaselinesConfig, load_baselines_config, load_data_config
from photodate.data.embeddings import EmbeddingCache

LABELS = load_data_config().labels
N_PER_DECADE = {"train": 3, "val": 1, "test": 1}

CFG = BaselinesConfig.model_validate(
    {
        "seed": 0,
        "n_jobs": 1,
        "clip_to_label_range": True,
        "ridge": {"alphas": [0.1, 10.0]},
        "logistic": {"cs": [0.1, 1.0], "max_iter": 300, "tol": 1e-4, "decade_midpoint_offset": 4.5},
        "knn": {"ks": [1, 3], "weightings": ["uniform", "similarity"], "chunk_size": 7},
        "random_forest": {
            "n_estimators": 5,
            "max_depths": [2, None],
            "min_samples_leafs": [1],
            "max_features": 1.0,
        },
        "image_stats": {"chunksize": 4, "checkpoint_every": 10},
        "bootstrap": {"n_resamples": 50, "level": 0.9, "seed": 0},
    }
)


@pytest.fixture
def dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pd.DataFrame, EmbeddingCache, pd.DataFrame]:
    """Photos covering every decade, their embeddings and their pixel statistics."""
    monkeypatch.setattr(paths, "IMAGES_DIR", tmp_path / "images")
    rng = np.random.default_rng(0)
    rows = []
    for split, n in N_PER_DECADE.items():
        for decade in LABELS.decades:
            for i in range(n):
                year = float(decade + rng.integers(0, 10))
                rows.append(
                    {
                        "id": f"{split}_{decade}_{i}",
                        "source": "loc" if i % 2 else "wikimedia",
                        "collection": "c",
                        "year": year,
                        "decade": decade,
                        "split": split,
                    }
                )
    photos = pd.DataFrame(rows)
    theta = (photos["year"].to_numpy() - 1860) / 140 * np.pi / 2
    vectors = np.column_stack(
        [np.cos(theta), np.sin(theta), 0.05 * rng.normal(size=(len(photos), 3))]
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    cache = EmbeddingCache(
        photos["id"].to_numpy(str),
        np.array(["x"] * len(photos)),
        vectors.astype(np.float32),
    )
    for row in photos.itertuples():
        path = paths.image_path(row.source, row.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        shade = int((row.year - 1860) / 140 * 255)
        Image.new("RGB", (12, 9), (shade, shade, 255 - shade)).save(path)

    csv = tmp_path / "photos.csv"
    photos.to_csv(csv, index=False)
    loaded = pipeline.load_photos(csv, LABELS)
    stats = pipeline.compute_image_stats(
        loaded, CFG, tmp_path / "cache" / "image_stats.csv", progress=False
    )
    return loaded, cache, stats


def _run(data: tuple, out_dir: Path, *, val_only: bool = False) -> dict:
    photos, cache, stats = data
    return pipeline.run_baselines(
        photos, cache, stats, cfg=CFG, labels=LABELS, out_dir=out_dir, val_only=val_only
    )


def test_shipped_config_is_valid() -> None:
    cfg = load_baselines_config()
    assert cfg.n_jobs <= 4
    assert len(cfg.logistic.cs) >= 2


def test_config_rejects_duplicate_or_nonpositive_grids() -> None:
    raw = CFG.model_dump()
    with pytest.raises(ValueError, match="duplicates"):
        BaselinesConfig.model_validate({**raw, "ridge": {"alphas": [1.0, 1.0]}})
    with pytest.raises(ValueError, match="> 0"):
        BaselinesConfig.model_validate({**raw, "knn": {**raw["knn"], "ks": [0, 3]}})


def test_val_only_run_never_writes_test_outputs(dataset: tuple, tmp_path: Path) -> None:
    out = tmp_path / "out"
    report = _run(dataset, out, val_only=True)
    assert sorted(p.name for p in out.iterdir()) == [pipeline.VAL_GRID, pipeline.VAL_PREDICTIONS]
    assert all("test" not in entry for entry in report["models"].values())
    # A val-only run leaves the test set unused, so it can be repeated.
    _run(dataset, out, val_only=True)


def test_full_run_writes_consistent_outputs(dataset: tuple, tmp_path: Path) -> None:
    photos = dataset[0]
    out = tmp_path / "out"
    report = _run(dataset, out)

    pred_cols = [f"pred_{name}" for name in models.MODEL_NAMES]
    for name, split in ((pipeline.VAL_PREDICTIONS, "val"), (pipeline.TEST_PREDICTIONS, "test")):
        table = pd.read_csv(out / name, dtype={"id": str})
        assert table.columns.tolist() == [*pipeline.ID_COLUMNS, *pred_cols]
        assert table["id"].tolist() == photos.loc[photos["split"] == split, "id"].tolist()
        values = table[pred_cols].to_numpy()
        assert np.isfinite(values).all()
        assert values.min() >= LABELS.min_year
        assert values.max() <= LABELS.max_year

    grid = pd.read_csv(out / pipeline.VAL_GRID)
    assert set(grid["model"]) == set(models.MODEL_NAMES)
    assert grid.groupby("model")["selected"].sum().eq(1).all()
    for model, group in grid.groupby("model"):
        assert group.loc[group["selected"], "mae"].item() == group["mae"].min(), model

    on_disk = json.loads((out / pipeline.METRICS).read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(report))
    assert on_disk["n_photos"] == {s: n * len(LABELS.decades) for s, n in N_PER_DECADE.items()}
    assert on_disk["image_stat_features"] == list(FEATURES)
    test_preds = pd.read_csv(out / pipeline.TEST_PREDICTIONS)
    for name in models.MODEL_NAMES:
        entry = on_disk["models"][name]
        assert set(entry["val"]) == {"mae", "within10", "decade_acc"}
        test = entry["test"]
        assert test["mae_ci_low"] <= test["mae"] <= test["mae_ci_high"]
        assert test["mae"] == pytest.approx(
            np.abs(test_preds[f"pred_{name}"] - test_preds["year"]).mean()
        )
    assert on_disk["models"][models.RIDGE]["params"]["alpha"] in CFG.ridge.alphas
    assert set(on_disk["models"][models.FOREST]["feature_importances"]) == set(FEATURES)


def test_test_set_is_evaluated_only_once(dataset: tuple, tmp_path: Path) -> None:
    out = tmp_path / "out"
    _run(dataset, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    for val_only in (False, True):
        with pytest.raises(pipeline.TestSetAlreadyUsedError, match="delete these files"):
            _run(dataset, out, val_only=val_only)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("name", [pipeline.TEST_PREDICTIONS, pipeline.METRICS])
def test_guard_trips_on_either_test_output(tmp_path: Path, name: str) -> None:
    pipeline.check_test_unused(tmp_path)
    (tmp_path / name).write_text("x", encoding="utf-8")
    with pytest.raises(pipeline.TestSetAlreadyUsedError, match=name):
        pipeline.check_test_unused(tmp_path)


def test_missing_embedding_fails_loudly(dataset: tuple, tmp_path: Path) -> None:
    photos, cache, stats = dataset
    keep = cache.ids != photos["id"].iloc[0]
    partial = EmbeddingCache(cache.ids[keep], cache.sha256[keep], cache.vectors[keep])
    with pytest.raises(KeyError, match="no cached embedding"):
        _run((photos, partial, stats), tmp_path / "out")
    assert not (tmp_path / "out" / pipeline.TEST_PREDICTIONS).exists()


def test_load_photos_rejects_inconsistent_decade(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"id": ["a"], "year": [1905.0], "decade": [1910], "source": ["loc"], "split": ["train"]}
    )
    frame.to_csv(tmp_path / "photos.csv", index=False)
    with pytest.raises(ValueError, match="disagrees"):
        pipeline.load_photos(tmp_path / "photos.csv", LABELS)
