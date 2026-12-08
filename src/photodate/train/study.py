"""The Stage 4 study: which runs to train, in what order, within a time budget.

Phases (each picks its winner by validation MAE, on the decade-stratified tuning
subset, ``study.tune_fraction`` of train for ``study.tune_epochs`` epochs):

1. **Backbone**: every backbone, full fine-tuning, decade classifier, over its
   lr grid (extended by one step when the best lr is at a grid edge).
2. **Head**: regression vs classification (argmax decade) vs classification
   (expected year from decade probabilities) on the best backbone.
3. **Depth**: frozen (head only) vs last block vs full fine-tuning.
4. **Grayscale augmentation** on or off.

Final runs then train on all of train (``study.full_epochs`` epochs) in
priority order: the selected configuration, the other head, the other depths,
the grayscale toggle, the learning curve, and the three backbones under the
phase-1 protocol. Tuning runs and the final selected, other-head and
other-depth runs are required: they always run, even past the deadline (which
is then recorded). An optional final run (grayscale toggle, learning curve,
other backbones) whose estimated duration does not fit before the deadline is
skipped and recorded. Each final run is evaluated on test once.

Nothing here imports torch: runs execute through an injected ``runner``
(``scripts/09_study.py`` starts one subprocess per run), so this logic is
unit-testable and a crash in one run cannot take the study down with it.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from typing import Any, Protocol

from photodate.atomic import write_json
from photodate.config import Backbone, TrainConfig
from photodate.train.spec import Decoder, Depth, Head, RunSpec

log = logging.getLogger(__name__)

Record = dict[str, Any]
_STARTUP_SECONDS = 45.0  # process start, weight loading, first-batch compile
# Final-run roles that must never be skipped: they are the study's comparisons.
REQUIRED_FINAL_ROLES = frozenset({"selected", "head", "depth"})
_EPOCH_OVERHEAD_SECONDS = 10.0


class Runner(Protocol):
    def train(self, spec: RunSpec, *, keep_best: bool, timeout_s: float) -> Record: ...
    def test(self, run_id: str) -> None: ...
    def load(self, run_id: str) -> Record | None: ...
    def tested(self, run_id: str) -> bool: ...


@dataclass
class Throughput:
    """Images per second, measured by the timing pass and refined by finished runs."""

    train: dict[tuple[str, str], float]
    eval: dict[str, float]

    @classmethod
    def from_timing(cls, timing: dict[str, Any]) -> Throughput:
        train = {
            (backbone, depth): float(entry["train_ips"])
            for backbone, entries in timing.items()
            for depth, entry in entries.items()
            if isinstance(entry, dict)
        }
        return cls(train, {b: float(e["eval_ips"]) for b, e in timing.items()})

    def update(self, spec: RunSpec, record: Record, batch_size: int) -> None:
        seconds = sum(h["train_seconds"] for h in record["history"])
        images = record["steps_per_epoch"] * batch_size * len(record["history"])
        if seconds > 0:
            self.train[(spec.backbone, spec.depth)] = images / seconds


@dataclass(frozen=True)
class Choice:
    """A selected configuration and the validation MAE that selected it."""

    spec: RunSpec
    decoder: Decoder
    mae: float


class StudyError(RuntimeError):
    """A run failed after its retries; the study stops so the cause can be fixed."""


class Study:
    def __init__(
        self,
        cfg: TrainConfig,
        runner: Runner,
        throughput: Throughput,
        *,
        n_train: int,
        n_val: int,
        deadline: datetime,
        decisions_path: Any,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = cfg
        self.runner = runner
        self.throughput = throughput
        self.n_train = n_train
        self.n_val = n_val
        self.deadline = deadline.timestamp()
        self.decisions_path = decisions_path
        self.clock = clock
        self.decisions: dict[str, Any] = {"skipped": [], "over_deadline": [], "final_runs": []}

    # --- specs ----------------------------------------------------------------------

    def tune_spec(
        self, backbone: Backbone, head: Head, depth: Depth, lr: float, head_lr: float | None = None
    ) -> RunSpec:
        if head_lr is None:
            head_lr = lr * self.cfg.optimizer.head_lr_mult
        return RunSpec(
            backbone,
            head,
            depth,
            lr,
            head_lr,
            self.cfg.study.tune_epochs,
            self.cfg.study.tune_fraction,
        )

    def final(self, spec: RunSpec, fraction: float = 1.0) -> RunSpec:
        return replace(spec, epochs=self.cfg.study.full_epochs, train_fraction=fraction)

    # --- running --------------------------------------------------------------------

    def estimate_seconds(self, spec: RunSpec) -> float:
        n_train = self.n_train * spec.train_fraction
        per_epoch = (
            n_train / self.throughput.train[(spec.backbone, spec.depth)]
            + self.n_val / self.throughput.eval[spec.backbone]
            + _EPOCH_OVERHEAD_SECONDS
        )
        return _STARTUP_SECONDS + spec.epochs * per_epoch

    def run(
        self, spec: RunSpec, *, keep_best: bool = False, phase: str, required: bool = True
    ) -> Record | None:
        """The finished record of ``spec``: reused, trained, or None if skipped for time.

        Only optional runs (``required=False``) are skipped; a required run that
        will not finish before the deadline still runs and is recorded.
        """
        done = self.runner.load(spec.run_id)
        if done is not None:
            return done
        estimate = self.estimate_seconds(spec)
        remaining = self.deadline - self.clock()
        if estimate > remaining and required:
            log.warning(
                "required run %s (%s) needs ~%.0f min with %.0f min left; running anyway",
                spec.run_id,
                phase,
                estimate / 60,
                remaining / 60,
            )
            self.decisions.setdefault("over_deadline", []).append(
                {"run_id": spec.run_id, "phase": phase, "estimate_min": round(estimate / 60, 1)}
            )
            self.save()
        elif estimate > remaining:
            log.warning(
                "skipping %s (%s): needs ~%.0f min, %.0f min left",
                spec.run_id,
                phase,
                estimate / 60,
                remaining / 60,
            )
            self.decisions["skipped"].append(
                {"run_id": spec.run_id, "phase": phase, "estimate_min": round(estimate / 60, 1)}
            )
            self.save()
            return None
        log.info("[%s] %s (estimate %.1f min)", phase, spec.run_id, estimate / 60)
        timeout = max(3 * estimate, estimate + 1200)
        last_error: Exception | None = None
        for attempt in range(self.cfg.study.retries + 1):
            try:
                record = self.runner.train(spec, keep_best=keep_best, timeout_s=timeout)
            except Exception as exc:  # the subprocess failed or timed out
                last_error = exc
                log.error("%s failed (attempt %d): %s", spec.run_id, attempt + 1, exc)
                continue
            self.throughput.update(spec, record, self.cfg.batch_size)
            return record
        raise StudyError(f"{spec.run_id} failed {self.cfg.study.retries + 1} times") from last_error

    def save(self) -> None:
        write_json(self.decisions_path, self.decisions)

    # --- selection helpers ----------------------------------------------------------

    @staticmethod
    def best_of(
        records: Sequence[tuple[RunSpec, Record]], decoder: Decoder | None = None
    ) -> Choice:
        """Lowest val MAE over runs (and over decoders unless one is given)."""
        choices = [
            Choice(spec, d, float(rec["best"][d]["mae"]))
            for spec, rec in records
            for d in spec.decoders
            if decoder is None or d == decoder
        ]
        if not choices:
            raise StudyError("no finished runs to choose from")
        return min(choices, key=lambda c: c.mae)

    def sweep(
        self,
        make: Callable[[float], RunSpec],
        grid: Sequence[float],
        phase: str,
        decoder: Decoder | None = None,
    ) -> list[tuple[RunSpec, Record]]:
        """Runs over ``grid``; one extra value beyond an edge that wins, if enabled."""
        grid = sorted(grid)
        done = self._finished([make(v) for v in grid], phase)
        if done and self.cfg.study.extend_lr_grid_at_edge and len(grid) > 1:
            best = self.best_of(done, decoder)
            values = [s.lr if s.depth != "frozen" else s.head_lr for s, _ in done]
            best_value = best.spec.lr if best.spec.depth != "frozen" else best.spec.head_lr
            step = grid[1] / grid[0]
            extra = None
            if math.isclose(best_value, min(values)):
                extra = best_value / step
            elif math.isclose(best_value, max(values)):
                extra = best_value * step
            if extra is not None:
                log.info(
                    "%s: best value %.0e is at the grid edge; trying %.0e", phase, best_value, extra
                )
                done += self._finished([make(extra)], phase)
        return done

    def _finished(self, specs: Sequence[RunSpec], phase: str) -> list[tuple[RunSpec, Record]]:
        out = []
        for spec in specs:
            record = self.run(spec, phase=phase)
            if record is not None:
                out.append((spec, record))
        return out

    # --- phases ---------------------------------------------------------------------

    def phase_backbone(self) -> Choice:
        per_backbone: dict[str, Any] = {}
        best: Choice | None = None
        for name, bcfg in self.cfg.backbones.items():
            runs = self.sweep(
                partial(self.tune_spec, name, "classification", "full"),
                bcfg.lr_grid,
                f"backbone:{name}",
            )
            if not runs:
                continue
            choice = self.best_of(runs)
            per_backbone[name] = {
                "lr": choice.spec.lr,
                "decoder": choice.decoder,
                "val_mae": choice.mae,
            }
            if best is None or choice.mae < best.mae:
                best = choice
        if best is None:
            raise StudyError("no backbone run finished")
        self.decisions["backbone"] = {"per_backbone": per_backbone, "selected": best.spec.backbone}
        self.save()
        return best

    def phase_head(self, backbone_choice: Choice) -> Choice:
        b = backbone_choice.spec.backbone
        ce_runs = self.sweep(
            lambda lr: self.tune_spec(b, "classification", "full", lr),
            self.cfg.backbones[b].lr_grid,
            "head:classification",
        )
        reg_runs = self.sweep(
            lambda lr: self.tune_spec(b, "regression", "full", lr),
            self.cfg.backbones[b].lr_grid,
            "head:regression",
        )
        groups: list[tuple[list[tuple[RunSpec, Record]], tuple[Decoder, ...]]] = [
            (ce_runs, ("argmax", "expected")),
            (reg_runs, ("regression",)),
        ]
        options = {d: self.best_of(runs, d) for runs, decoders in groups if runs for d in decoders}
        best = min(options.values(), key=lambda c: c.mae)
        self.decisions["head"] = {
            "options": {d: {"lr": c.spec.lr, "val_mae": c.mae} for d, c in options.items()},
            "selected": best.decoder,
        }
        self.save()
        return best

    def phase_depth(self, head_choice: Choice) -> Choice:
        spec, decoder = head_choice.spec, head_choice.decoder
        frozen = self.sweep(
            lambda h: self.tune_spec(spec.backbone, spec.head, "frozen", 0.0, head_lr=h),
            self.cfg.study.frozen_head_lr_grid,
            "depth:frozen",
            decoder,
        )
        last = self.sweep(
            lambda lr: self.tune_spec(spec.backbone, spec.head, "last_block", lr),
            [spec.lr * m for m in self.cfg.study.last_block_lr_mults],
            "depth:last_block",
            decoder,
        )
        options: dict[str, Choice] = {"full": head_choice}
        for depth, runs in (("frozen", frozen), ("last_block", last)):
            if runs:
                options[depth] = self.best_of(runs, decoder)
        best = min(options.values(), key=lambda c: c.mae)
        self.decisions["depth"] = {
            "options": {
                d: {"lr": c.spec.lr, "head_lr": c.spec.head_lr, "val_mae": c.mae}
                for d, c in options.items()
            },
            "selected": best.spec.depth,
        }
        self.save()
        return best

    def phase_grayscale(self, depth_choice: Choice) -> Choice:
        spec = replace(depth_choice.spec, grayscale_aug=True)
        record = self.run(spec, phase="grayscale")
        best = depth_choice
        if record is not None:
            gray = Choice(
                spec, depth_choice.decoder, float(record["best"][depth_choice.decoder]["mae"])
            )
            if gray.mae < depth_choice.mae:
                best = gray
            self.decisions["grayscale"] = {
                "off_val_mae": depth_choice.mae,
                "on_val_mae": gray.mae,
                "selected": best.spec.grayscale_aug,
            }
        self.save()
        return best

    # --- final runs -----------------------------------------------------------------

    def final_specs(self, selected: Choice) -> list[tuple[str, RunSpec]]:
        """Final full-data runs in priority order (duplicates removed)."""
        s = selected.spec
        head_opts = self.decisions.get("head", {}).get("options", {})
        depth_opts = self.decisions.get("depth", {}).get("options", {})
        specs: list[tuple[str, RunSpec]] = [("selected", self.final(s))]
        other_head: Head = "regression" if s.head == "classification" else "classification"
        other_decoder = "regression" if other_head == "regression" else "expected"
        if s.depth == "full" and other_decoder in head_opts:
            other_lr = float(head_opts[other_decoder]["lr"])
        else:
            other_lr = s.lr
        specs.append(
            (
                "head",
                self.final(
                    replace(
                        s,
                        head=other_head,
                        lr=other_lr,
                        head_lr=other_lr * self.cfg.optimizer.head_lr_mult
                        if s.depth != "frozen"
                        else s.head_lr,
                    )
                ),
            )
        )
        for depth in ("frozen", "last_block", "full"):
            if depth != s.depth and depth in depth_opts:
                opt = depth_opts[depth]
                specs.append(
                    (
                        "depth",
                        self.final(
                            replace(
                                s, depth=depth, lr=float(opt["lr"]), head_lr=float(opt["head_lr"])
                            )
                        ),
                    )
                )
        specs.append(("grayscale", self.final(replace(s, grayscale_aug=not s.grayscale_aug))))
        for fraction in sorted(self.cfg.study.learning_curve_fractions):
            if fraction < 1:
                specs.append(("learning_curve", self.final(s, fraction)))
        per_backbone = self.decisions.get("backbone", {}).get("per_backbone", {})
        protocol = [
            self.final(self.tune_spec(name, "classification", "full", float(info["lr"])))
            for name, info in per_backbone.items()
        ]
        protocol.sort(key=lambda spec: (spec.backbone != s.backbone, self.estimate_seconds(spec)))
        specs += [("backbone", spec) for spec in protocol]
        seen: set[str] = set()
        unique = []
        for phase, spec in specs:
            if spec.run_id not in seen:
                seen.add(spec.run_id)
                unique.append((phase, spec))
        return unique

    def run_finals(self, selected: Choice) -> list[str]:
        finished = []
        for phase, spec in self.final_specs(selected):
            record = self.run(
                spec, keep_best=True, phase=f"final:{phase}", required=phase in REQUIRED_FINAL_ROLES
            )
            if record is not None:
                finished.append(spec.run_id)
                self.decisions["final_runs"].append({"run_id": spec.run_id, "role": phase})
                self.decisions["final_runs"] = _dedupe(self.decisions["final_runs"])
                self.save()
                self.test_finals([spec.run_id])  # results arrive as each model finishes
        return finished

    def test_finals(self, run_ids: Sequence[str]) -> None:
        """Evaluate untested final runs on test; a failure is logged and retried later."""
        for run_id in run_ids:
            if self.runner.tested(run_id):
                continue
            log.info("[test] %s", run_id)
            try:
                self.runner.test(run_id)
            except Exception:
                log.exception("test evaluation of %s failed", run_id)

    def execute(self) -> None:
        backbone = self.phase_backbone()
        head = self.phase_head(backbone)
        depth = self.phase_depth(head)
        selected = self.phase_grayscale(depth)
        self.decisions["selected"] = {"run_id": selected.spec.run_id, "decoder": selected.decoder}
        self.save()
        finals = self.run_finals(selected)
        self.test_finals(finals)
        log.info(
            "study finished: %d final runs, %d skipped", len(finals), len(self.decisions["skipped"])
        )


def _dedupe(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out = []
    for row in rows:
        if row["run_id"] not in seen:
            seen.add(row["run_id"])
            out.append(row)
    return out
