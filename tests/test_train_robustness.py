"""Archive folds, held-out filtering and the extra-run plan."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
from pydantic import ValidationError

from photodate.config import RobustnessConfig, load_train_config
from photodate.train.data import archive_folds, without_fold
from photodate.train.robustness import plan
from photodate.train.spec import RunSpec


def _photos() -> pd.DataFrame:
    rows = []
    sizes = {"big": 6, "mid": 4, "small": 2, "tiny": 1}
    for collection, n in sizes.items():
        for decade in (1900, 1950):
            rows += [
                {
                    "id": f"{collection}{decade}{i}",
                    "source": "loc",
                    "collection": collection,
                    "decade": decade,
                }
                for i in range(n)
            ]
    rows += [{"id": f"w{i}", "source": "wiki", "collection": "x", "decade": 1900} for i in range(3)]
    return pd.DataFrame(rows)


def test_archive_folds_are_balanced_deterministic_and_complete() -> None:
    photos = _photos()
    folds = archive_folds(photos, "loc", 2)
    assert set(folds.index) == {"big", "mid", "small", "tiny"}
    assert (
        folds.to_dict() == archive_folds(photos.sample(frac=1, random_state=1), "loc", 2).to_dict()
    )
    sizes = photos[photos.source == "loc"].groupby("collection").size()
    per_fold = sizes.groupby(folds).sum()
    assert abs(per_fold[0] - per_fold[1]) <= 2  # 12+2 vs 8+4 (+2 tiny somewhere)


def test_archive_folds_rejects_too_few_collections() -> None:
    with pytest.raises(ValueError, match="fewer than"):
        archive_folds(_photos(), "wiki", 2)
    with pytest.raises(ValueError, match="n_folds"):
        archive_folds(_photos(), "loc", 1)


def test_without_fold_drops_only_that_folds_archives() -> None:
    photos = _photos()
    folds = archive_folds(photos, "loc", 2)
    out = without_fold(photos, photos, "loc", 2, 0)
    held = set(folds[folds == 0].index)
    assert not set(out.collection) & held
    assert len(out) == len(photos) - photos.collection.isin(held).sum()
    assert (out.source == "wiki").sum() == 3  # other sources are untouched
    with pytest.raises(ValueError, match="fold"):
        without_fold(photos, photos, "loc", 2, 2)


BASE = RunSpec("clip_vitb32", "classification", "last_block", 1e-4, 1e-3, 6, 1.0)


def test_plan_orders_holdout_first_and_has_unique_ids() -> None:
    cfg = RobustnessConfig(
        base_runs={"selected": "a", "full": "b"},
        extra_seeds=(2, 3),
        holdout_run="selected",
        holdout_source="loc",
        holdout_folds=2,
    )
    full = RunSpec("clip_vitb32", "classification", "full", 1e-5, 1e-4, 6, 1.0)
    runs = plan(cfg, {"selected": BASE, "full": full})
    assert [(r.base, r.seed, r.fold) for r in runs[:2]] == [
        ("selected", None, 0),
        ("selected", None, 1),
    ]
    assert len(runs) == 2 + 2 + 4 + 2
    assert len({r.spec.run_id for r in runs}) == len(runs)
    assert runs[-1].spec.depth == "full" and runs[-1].spec.holdout_fold is None
    with pytest.raises(ValueError, match="no spec"):
        plan(cfg, {"selected": BASE})


def test_robustness_config_validation() -> None:
    with pytest.raises(ValidationError, match="holdout_run"):
        RobustnessConfig(
            base_runs={"a": "x"},
            extra_seeds=(),
            holdout_run="b",
            holdout_source="loc",
            holdout_folds=2,
        )
    with pytest.raises(ValidationError, match="duplicates"):
        RobustnessConfig(
            base_runs={"a": "x"},
            extra_seeds=(1, 1),
            holdout_run="a",
            holdout_source="loc",
            holdout_folds=2,
        )
    assert load_train_config().robustness.holdout_run in load_train_config().robustness.base_runs


def test_run_id_marks_seed_and_fold_and_keeps_old_ids() -> None:
    assert BASE.run_id == "clip_vitb32-classification-last_block-lr1e-04-hlr1e-03-f1-e6"
    assert replace(BASE, seed=5, holdout_fold=1).run_id.endswith("-e6-s5-ho1")
    assert RunSpec.from_json(replace(BASE, seed=5).to_json()) == replace(BASE, seed=5)
    with pytest.raises(ValueError, match="holdout_fold"):
        replace(BASE, holdout_fold=-1)
