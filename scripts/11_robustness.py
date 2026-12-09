"""Train and test the extra final runs: seed spread and held-out archives (resumable).

Retrains the selected and full fine-tuning runs with extra seeds, and the
selected run without each fold of Library of Congress archives (see
``configs/train.yaml`` ``robustness``). Each run is a ``scripts/08_train.py``
child process; each final model is tested once. Rerunning skips tested runs and
resumes an interrupted one from its last epoch. Writes ``robustness_runs.csv``
and ``archive_folds.csv`` to the study results.

    caffeinate -ims uv run python scripts/11_robustness.py
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from photodate import paths
from photodate.atomic import write_csv
from photodate.config import load_train_config
from photodate.logs import setup_logging
from photodate.train.data import archive_folds, load_photos
from photodate.train.robustness import plan
from photodate.train.runner import LOG_DIR, SubprocessRunner
from photodate.train.spec import RunSpec

log = logging.getLogger("robustness")

RUN_TIMEOUT_S = 3 * 3600  # far above the longest final run (about 20 minutes)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true", help="list the runs and stop")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_DIR / "robustness.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
    logging.getLogger().addHandler(handler)

    cfg = load_train_config()
    rob = cfg.robustness
    results = paths.STUDY_DIR
    runner = SubprocessRunner(results)
    base_specs = {}
    for name, run_id in rob.base_runs.items():
        record = runner.load(run_id)
        if record is None:
            raise SystemExit(f"base run {name} ({run_id}) has no run record")
        base_specs[name] = RunSpec(**record["spec"])
    runs = plan(rob, base_specs)

    folds = archive_folds(load_photos(), rob.holdout_source, rob.holdout_folds)
    write_csv(results / "archive_folds.csv", folds.reset_index())
    table = pd.DataFrame(
        [
            {"base": r.base, "seed": r.seed or cfg.seed, "fold": r.fold, "run_id": r.spec.run_id}
            for r in runs
        ]
    ).astype({"fold": "Int64"})
    write_csv(results / "robustness_runs.csv", table)
    log.info("%d extra runs planned", len(runs))
    if args.dry_run:
        for r in runs:
            log.info("  %s", r.spec.run_id)
        return 0

    failed = []
    for i, r in enumerate(runs, 1):
        run_id = r.spec.run_id
        if runner.tested(run_id):
            log.info("[%d/%d] %s: already tested", i, len(runs), run_id)
            continue
        log.info("[%d/%d] %s: training", i, len(runs), run_id)
        try:
            if runner.load(run_id) is None:
                for attempt in range(cfg.study.retries + 1):
                    try:
                        runner.train(r.spec, keep_best=True, timeout_s=RUN_TIMEOUT_S)
                        break
                    except RuntimeError:
                        if attempt == cfg.study.retries:
                            raise
                        log.warning("%s failed; resuming from its last checkpoint", run_id)
            runner.test(run_id)
            metrics = json.loads((results / "test_metrics" / f"{run_id}.json").read_text())
            log.info("[%d/%d] %s: test %s", i, len(runs), run_id, _brief(metrics))
        except RuntimeError:
            log.exception("%s failed; moving on", run_id)
            failed.append(run_id)
    if failed:
        log.error("%d runs failed: %s", len(failed), failed)
        return 1
    return 0


def _brief(metrics: dict[str, object]) -> str:
    """Test MAE of each decoder on the colour photos, e.g. ``expected MAE 8.85``."""
    return ", ".join(
        f"{k} MAE {v['mae']:.2f}"
        for k, v in metrics.items()
        if isinstance(v, dict) and "mae" in v and not k.endswith("_gray")
    )


if __name__ == "__main__":
    raise SystemExit(main())
