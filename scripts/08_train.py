"""Stage 4: train one model, time the backbones, or evaluate a final model on test.

    uv run python scripts/08_train.py run --spec '<RunSpec JSON>' [--keep-best]
    uv run python scripts/08_train.py timing
    uv run python scripts/08_train.py test --run-id <run_id>

``run`` resumes from ``checkpoints/<run_id>/last.pt`` and does nothing if the
run already finished. ``test`` refuses to evaluate a model twice.
scripts/09_study.py drives all three; this CLI is for single steps.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from photodate.config import load_data_config, load_train_config
from photodate.device import get_device
from photodate.logs import setup_logging
from photodate.train.engine import Engine, StudyPaths
from photodate.train.spec import RunSpec

log = logging.getLogger("train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    parser.add_argument("--results-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="train one RunSpec (resumable)")
    run.add_argument("--spec", required=True, help="RunSpec as JSON")
    run.add_argument("--keep-best", action="store_true", help="save best weights (final runs)")
    sub.add_parser("timing", help="measure img/s per backbone and depth")
    test = sub.add_parser("test", help="evaluate a finished final run on test, once")
    test.add_argument("--run-id", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    defaults = StudyPaths()
    study_paths = StudyPaths(
        results=args.results_dir or defaults.results,
        checkpoints=args.checkpoint_dir or defaults.checkpoints,
    )
    engine = Engine(load_train_config(), load_data_config().labels, get_device(), study_paths)
    if args.command == "run":
        record = engine.train(RunSpec.from_json(args.spec), keep_best=args.keep_best)
        log.info("best val: %s", record["best"])
    elif args.command == "timing":
        engine.timing()
    else:
        log.info("test: %s", engine.test(args.run_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
