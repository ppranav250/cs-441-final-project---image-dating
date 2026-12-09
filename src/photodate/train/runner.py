"""Run one training step per child process (``scripts/08_train.py``), logging to a file."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from photodate import paths
from photodate.train.spec import RunSpec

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
