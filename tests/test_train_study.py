"""The study's phase logic, with a fake runner (no torch, no GPU)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from photodate.config import load_train_config
from photodate.train.spec import RunSpec
from photodate.train.study import Study, StudyError, Throughput

CFG = load_train_config()
BASE = {"clip_vitb32": 10.0, "resnet50": 12.0, "convnext_tiny": 14.0}
BEST_LR = {"clip_vitb32": 3e-5, "resnet50": 1e-4, "convnext_tiny": 1e-4}


def fake_mae(spec: RunSpec, decoder: str) -> float:
    mae = BASE[spec.backbone]
    if spec.depth == "frozen":
        mae += 4 + abs(math.log10(spec.head_lr / 3e-3))
    else:
        mae += abs(math.log10(spec.lr / BEST_LR[spec.backbone]))
        mae += {"full": 0.0, "last_block": 1.0}[spec.depth]
    mae += {"expected": 0.0, "argmax": 1.5, "regression": 0.5}[decoder]
    mae -= 0.3 if spec.grayscale_aug else 0.0
    mae -= 1.0 if spec.train_fraction == 1 else 0.0
    return mae


class FakeRunner:
    def __init__(self, fail: set[str] | None = None) -> None:
        self.records: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, bool]] = []
        self.tests: list[str] = []
        self.events: list[tuple[str, str]] = []
        self.fail = fail or set()

    def train(self, spec: RunSpec, *, keep_best: bool, timeout_s: float) -> dict[str, Any]:
        self.calls.append((spec.run_id, keep_best))
        self.events.append(("train", spec.run_id))
        if spec.run_id in self.fail:
            raise RuntimeError("boom")
        record = {
            "best": {d: {"mae": fake_mae(spec, d), "epoch": 1} for d in spec.decoders},
            "history": [{"train_seconds": 60.0}],
            "steps_per_epoch": 100,
        }
        self.records[spec.run_id] = record
        return record

    def test(self, run_id: str) -> None:
        self.tests.append(run_id)
        self.events.append(("test", run_id))

    def load(self, run_id: str) -> dict[str, Any] | None:
        return self.records.get(run_id)

    def tested(self, run_id: str) -> bool:
        return run_id in self.tests


def make_study(tmp_path: Path, runner: FakeRunner, hours: float = 100) -> Study:
    throughput = Throughput(
        {(b, d): 200.0 for b in BASE for d in ("full", "last_block", "frozen")},
        dict.fromkeys(BASE, 500.0),
    )
    return Study(
        CFG,
        runner,
        throughput,
        n_train=36_000,
        n_val=4_000,
        deadline=datetime.now() + timedelta(hours=hours),
        decisions_path=tmp_path / "decisions.json",
    )


def test_full_study_selects_val_best_and_tests_each_final_once(tmp_path: Path) -> None:
    runner = FakeRunner()
    study = make_study(tmp_path, runner)
    study.execute()
    d = study.decisions
    assert d["backbone"]["selected"] == "clip_vitb32"
    assert d["backbone"]["per_backbone"]["resnet50"]["lr"] == pytest.approx(1e-4)
    assert d["head"]["selected"] == "expected"
    assert d["depth"]["selected"] == "full"
    assert d["grayscale"]["selected"] is True
    finals = [row["run_id"] for row in d["final_runs"]]
    assert finals[0] == d["selected"]["run_id"].replace("-f0.25-e4", "-f1-e6")
    assert sorted(runner.tests) == sorted(finals) and len(set(finals)) == len(finals)
    roles = [row["role"] for row in d["final_runs"]]
    assert roles.index("learning_curve") < roles.index("backbone")
    # Only final runs keep their best weights.
    assert all(keep == (rid in finals) for rid, keep in runner.calls)
    # Each spec trained once even when several phases ask for it.
    assert len(runner.calls) == len({rid for rid, _ in runner.calls})
    assert (tmp_path / "decisions.json").exists()
    # Each final model is scored on test before the next final run starts.
    order = [e for e in runner.events if e[1] in finals]
    assert order == [(kind, rid) for rid in finals for kind in ("train", "test")]


def test_lr_grid_extends_once_at_an_edge(tmp_path: Path) -> None:
    runner = FakeRunner()
    study = make_study(tmp_path, runner)
    old = BEST_LR["resnet50"]
    BEST_LR["resnet50"] = 1e-3  # above the top of the grid
    try:
        study.phase_backbone()
    finally:
        BEST_LR["resnet50"] = old
    resnet = [rid for rid, _ in runner.calls if rid.startswith("resnet50")]
    assert len(resnet) == len(CFG.backbones["resnet50"].lr_grid) + 1
    assert any("-lr1e-03-" in rid for rid in resnet)  # one grid step (x3.3) above 3e-4


def test_only_optional_runs_are_skipped_when_time_runs_out(tmp_path: Path) -> None:
    runner = FakeRunner()
    study = make_study(tmp_path, runner, hours=0.01)
    study.execute()
    d = study.decisions
    # Every comparison still ran: tuning phases plus the selected/head/depth finals.
    assert {"backbone", "head", "depth", "grayscale"} <= set(d)
    roles = {row["role"] for row in d["final_runs"]}
    assert roles == {"selected", "head", "depth"}
    assert d["over_deadline"]
    skipped = {row["phase"] for row in d["skipped"]}
    assert skipped == {"final:grayscale", "final:learning_curve", "final:backbone"}


def test_repeated_failure_stops_the_study(tmp_path: Path) -> None:
    spec = make_study(tmp_path, FakeRunner()).tune_spec(
        "clip_vitb32", "classification", "full", 1e-5
    )
    runner = FakeRunner(fail={spec.run_id})
    study = make_study(tmp_path, runner)
    with pytest.raises(StudyError):
        study.run(spec, phase="test")
    assert len(runner.calls) == CFG.study.retries + 1
