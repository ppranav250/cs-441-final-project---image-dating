"""Stage 4: run the whole fine-tuning study within a deadline (resumable).

Times every backbone, runs the tuning phases (backbone, head, depth, grayscale
augmentation) on a training subset, trains the final models on all of train in
priority order until the deadline, and evaluates each final model on test once.
Each run is a separate ``scripts/08_train.py`` process with its own log under
``data/logs/finetune/``. Rerunning resumes: finished runs are reused and an
interrupted run continues from its last epoch.

    caffeinate -ims uv run python scripts/09_study.py --deadline 2026-12-08T10:15
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from photodate import paths
from photodate.config import load_train_config
from photodate.logs import setup_logging
from photodate.train.spec import RunSpec
from photodate.train.study import Study, StudyError, Throughput
from photodate.train.summary import write_summary

log = logging.getLogger("study")

TRAIN_SCRIPT = paths.PROJECT_ROOT / "scripts" / "08_train.py"
LOG_DIR = paths.LOGS_DIR / "finetune"


class SubprocessRunner:
    """Runs ``scripts/08_train.py`` in a child process per run, logging to a file."""

    def __init__(self, results_dir: Path) -> None:
        self.results_dir = results_dir

    def _call(self, args: list[str], log_name: str, timeout_s: float | None) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"{log_name}.log"
        cmd = [sys.executable, str(TRAIN_SCRIPT), *args]
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} {' '.join(args[:1])}\n")
            fh.flush()
            proc = subprocess.run(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
                cwd=paths.PROJECT_ROOT,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"exit code {proc.returncode}; see {log_path}")

    def train(self, spec: RunSpec, *, keep_best: bool, timeout_s: float) -> dict[str, Any]:
        args = ["run", "--spec", spec.to_json()] + (["--keep-best"] if keep_best else [])
        self._call(args, spec.run_id, timeout_s)
        record = self.load(spec.run_id)
        if record is None:
            raise RuntimeError(f"{spec.run_id} exited cleanly without a run record")
        return record

    def test(self, run_id: str) -> None:
        self._call(["test", "--run-id", run_id], f"test-{run_id}", None)

    def timing(self) -> None:
        self._call(["timing"], "timing", None)

    def load(self, run_id: str) -> dict[str, Any] | None:
        path = self.results_dir / "runs" / f"{run_id}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def tested(self, run_id: str) -> bool:
        return (self.results_dir / "test_metrics" / f"{run_id}.json").exists()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--deadline",
        required=True,
        type=datetime.fromisoformat,
        help="local time by which training must end, e.g. 2026-12-08T10:15",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_DIR / "study.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
    logging.getLogger().addHandler(handler)

    results = paths.STUDY_DIR
    cfg = load_train_config()
    runner = SubprocessRunner(results)
    timing_path = results / "timing.json"
    if not timing_path.exists():
        log.info("timing every backbone and depth")
        runner.timing()
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    photos = pd.read_csv(paths.METADATA_DIR / "photos.csv", usecols=["split"])
    counts = photos["split"].value_counts()
    n_train = int(counts["train"])
    for name, entry in timing.items():
        minutes = {
            depth: round(n_train / e["train_ips"] / 60, 1)
            for depth, e in entry.items()
            if isinstance(e, dict)
        }
        log.info("%s: minutes per epoch on all of train %s", name, minutes)

    study = Study(
        cfg,
        runner,
        Throughput.from_timing(timing),
        n_train=n_train,
        n_val=int(counts["val"]),
        deadline=args.deadline,
        decisions_path=results / "decisions.json",
    )
    decisions_path = results / "decisions.json"
    if decisions_path.exists():  # keep skip notes etc. across restarts
        study.decisions.update(json.loads(decisions_path.read_text(encoding="utf-8")))
    try:
        study.execute()
    except StudyError:
        log.exception("study stopped")
        return 1
    finally:
        write_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
