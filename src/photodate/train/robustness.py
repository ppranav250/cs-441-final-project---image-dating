"""Extra final runs: training-seed spread and held-out archives.

Each base run (a finished final run of the study) is retrained with every extra
seed. The held-out run is also retrained once per archive fold, without that
fold's train and val photos, with the study seed and every extra seed. Runs are
ordered so the most informative finish first if the night runs short.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from photodate.config import RobustnessConfig
from photodate.train.spec import RunSpec


@dataclass(frozen=True)
class PlannedRun:
    base: str  # name in ``RobustnessConfig.base_runs``
    seed: int | None  # None: the study seed
    fold: int | None  # archive fold left out, if any
    spec: RunSpec


def plan(cfg: RobustnessConfig, base_specs: dict[str, RunSpec]) -> list[PlannedRun]:
    """Every extra run, most informative first, without duplicates."""
    missing = set(cfg.base_runs) - set(base_specs)
    if missing:
        raise ValueError(f"no spec for base runs {sorted(missing)}")

    def run(base: str, seed: int | None, fold: int | None) -> PlannedRun:
        spec = replace(base_specs[base], seed=seed, holdout_fold=fold)
        return PlannedRun(base, seed, fold, spec)

    folds = range(cfg.holdout_folds)
    held = cfg.holdout_run
    others = [b for b in cfg.base_runs if b != held]
    runs = [run(held, None, f) for f in folds]
    runs += [run(held, s, None) for s in cfg.extra_seeds]
    runs += [run(held, s, f) for s in cfg.extra_seeds for f in folds]
    runs += [run(b, s, None) for b in others for s in cfg.extra_seeds]
    ids = [r.spec.run_id for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("planned runs share a run id")
    return runs
