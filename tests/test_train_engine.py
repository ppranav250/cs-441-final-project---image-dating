"""End to end on CPU with a small randomly initialised model and synthetic photos."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from photodate import paths
from photodate.config import BackboneConfig, RobustnessConfig, load_data_config, load_train_config
from photodate.train import engine as engine_mod
from photodate.train.engine import Engine, StudyPaths
from photodate.train.spec import RunSpec
from photodate.train.summary import summary_table

LABELS = load_data_config().labels


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, StudyPaths]:
    monkeypatch.setattr(paths, "IMAGES_DIR", tmp_path / "images")
    rng = np.random.default_rng(0)
    rows = []
    for decade in LABELS.decades:
        for split, n in (("train", 4), ("val", 2), ("test", 2)):
            for _ in range(n):
                pid = f"t_{len(rows):04d}"
                path = paths.image_path("t", pid)
                path.parent.mkdir(parents=True, exist_ok=True)
                shade = int((decade - 1860) * 1.8)  # a learnable signal
                pixels = np.clip(rng.normal(shade, 10, (40, 48, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(pixels).save(path)
                rows.append(
                    {
                        "id": pid,
                        "source": "t",
                        "collection": f"c{len(rows) % 4}",
                        "year": decade + 4.5,
                        "decade": decade,
                        "split": split,
                    }
                )
    photos = tmp_path / "photos.csv"
    pd.DataFrame(rows).to_csv(photos, index=False)
    cfg = load_train_config().model_copy(
        update={
            "image_size": 32,
            "batch_size": 8,
            "eval_batch_size": 16,
            "loader_threads": 2,
            "prefetch_batches": 2,
            "robustness": RobustnessConfig(
                base_runs={"a": "x"},
                extra_seeds=(1,),
                holdout_run="a",
                holdout_source="t",
                holdout_folds=2,
            ),
            "backbones": {
                "resnet50": BackboneConfig(
                    timm_name="resnet18", last_block=("layer4",), lr_grid=(1e-3,)
                )
            },
        }
    )
    study_paths = StudyPaths(results=tmp_path / "results", checkpoints=tmp_path / "ckpt")
    engine = Engine(cfg, LABELS, torch.device("cpu"), study_paths, photos, pretrained=False)
    return engine, study_paths


SPEC = RunSpec("resnet50", "classification", "last_block", 1e-3, 1e-2, 2, 1.0)


def test_train_writes_record_predictions_and_best_weights(setup: tuple[Engine, StudyPaths]) -> None:
    engine, sp = setup
    record = engine.train(SPEC, keep_best=True)
    assert len(record["history"]) == 2 and set(record["best"]) == {"argmax", "expected"}
    saved = json.loads(sp.run_json(SPEC.run_id).read_text())
    assert saved["spec"]["depth"] == "last_block"
    preds = pd.read_csv(sp.val_predictions(SPEC.run_id))
    assert len(preds) == 28 and {"pred_argmax", "pred_expected"} <= set(preds.columns)
    ckpt = sp.ckpt_dir(SPEC.run_id)
    assert (ckpt / "best-argmax.pt").exists() and not (ckpt / "last.pt").exists()
    assert engine.train(SPEC, keep_best=True) == saved  # finished runs are not retrained


def test_resume_after_a_crash(
    setup: tuple[Engine, StudyPaths], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, sp = setup
    spec = RunSpec("resnet50", "regression", "full", 1e-3, 1e-2, 2, 1.0)
    original = Engine._validate
    calls = {"n": 0}

    def crash_on_second_epoch(self: Engine, run: Any, epoch: int, *args: Any, **kw: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        original(self, run, epoch, *args, **kw)

    monkeypatch.setattr(Engine, "_validate", crash_on_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        engine.train(spec, keep_best=False)
    assert (sp.ckpt_dir(spec.run_id) / "last.pt").exists()
    assert not sp.run_json(spec.run_id).exists()
    monkeypatch.setattr(Engine, "_validate", original)
    record = engine.train(spec, keep_best=False)
    assert [h["epoch"] for h in record["history"]] == [1, 2]


def test_test_set_is_evaluated_once(setup: tuple[Engine, StudyPaths]) -> None:
    engine, sp = setup
    engine.train(SPEC, keep_best=True)
    report = engine.test(SPEC.run_id)
    assert {"argmax", "argmax_gray", "expected", "expected_gray"} <= set(report)
    frame = pd.read_csv(sp.test_predictions(SPEC.run_id))
    assert len(frame) == 28 and "pred_expected_gray" in frame.columns
    with pytest.raises(FileExistsError):
        engine.test(SPEC.run_id)
    table = summary_table(sp.results)
    assert set(table["decoder"]) == {"argmax", "expected"} and table["test_mae"].notna().all()


def test_lr_schedule_warms_up_then_decays() -> None:
    factors = [engine_mod.lr_factor(s, 100, 10) for s in range(101)]
    assert factors[9] == pytest.approx(1.0) and factors[100] == pytest.approx(0.0)
    assert all(a >= b for a, b in itertools.pairwise(factors[10:]))


def test_holdout_fold_drops_its_archives_from_train_and_val(
    setup: tuple[Engine, StudyPaths],
) -> None:
    engine, sp = setup
    spec = replace(SPEC, epochs=1, seed=7, holdout_fold=0)
    record = engine.train(spec, keep_best=False)
    assert record["spec"]["holdout_fold"] == 0 and record["spec"]["seed"] == 7
    assert record["train_images"] == 14 * 4 // 2  # two of four collections left out
    assert len(pd.read_csv(sp.val_predictions(spec.run_id))) == 14
