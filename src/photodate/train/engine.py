"""Training, validation, timing and the once-only test evaluation of one run.

Outputs (``StudyPaths``):

- ``results/finetune/runs/<run_id>.json``: spec, per-epoch history and the best
  validation epoch per decoder. Its existence marks the run as finished.
- ``results/finetune/val_predictions/<run_id>.csv``: validation predictions of
  each decoder's best epoch.
- ``checkpoints/<run_id>/last.pt``: model, optimiser and scheduler state after
  each epoch (deleted when the run finishes); ``best-<decoder>.pt``: weights of
  the best validation epoch, kept for final runs.
- ``results/finetune/test_predictions/<run_id>.csv`` and ``test_metrics/``:
  written once per final run; a second evaluation is refused.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from photodate import paths
from photodate.atomic import write_atomic, write_csv, write_json
from photodate.config import BackboneConfig, LabelConfig, TrainConfig
from photodate.eval import metrics
from photodate.reproducibility import seed_everything
from photodate.train.data import (
    BatchLoader,
    EvalTransform,
    TrainTransform,
    load_photos,
    load_split,
    stratified_subset,
    without_fold,
)
from photodate.train.models import (
    YearCodec,
    YearModel,
    build_model,
    configure_depth,
    normalisation,
    param_groups,
    set_train_mode,
)
from photodate.train.spec import Decoder, Depth, RunSpec

log = logging.getLogger(__name__)

_LOG_EVERY_STEPS = 100
_FINITE_CHECK_STEPS = 25


@dataclass(frozen=True)
class StudyPaths:
    results: Path = paths.STUDY_DIR
    checkpoints: Path = paths.CHECKPOINT_DIR

    def run_json(self, run_id: str) -> Path:
        return self.results / "runs" / f"{run_id}.json"

    def val_predictions(self, run_id: str) -> Path:
        return self.results / "val_predictions" / f"{run_id}.csv"

    def test_predictions(self, run_id: str) -> Path:
        return self.results / "test_predictions" / f"{run_id}.csv"

    def test_metrics(self, run_id: str) -> Path:
        return self.results / "test_metrics" / f"{run_id}.json"

    def timing(self) -> Path:
        return self.results / "timing.json"

    def ckpt_dir(self, run_id: str) -> Path:
        return self.checkpoints / run_id


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup to 1 over ``warmup`` steps, then cosine decay to 0 at ``total``.

    >>> [round(lr_factor(s, 10, 2), 3) for s in (0, 1, 2, 6, 10)]
    [0.5, 1.0, 1.0, 0.5, 0.0]
    """
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _save_torch(path: Path, obj: object) -> None:
    write_atomic(path, lambda fh: torch.save(obj, fh))


@dataclass
class _Run:
    """Mutable state of one training run; ``state_dict`` is what ``last.pt`` holds."""

    spec: RunSpec
    bcfg: BackboneConfig
    model: YearModel
    optimiser: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LambdaLR
    loader: BatchLoader
    train: pd.DataFrame
    val: pd.DataFrame
    years: torch.Tensor
    decades: torch.Tensor
    stats: tuple[torch.Tensor, torch.Tensor]
    last_path: Path
    val_pred: pd.DataFrame
    history: list[dict[str, Any]] = field(default_factory=list)
    best: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def epochs_done(self) -> int:
        return len(self.history)

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "history": self.history,
            "best": self.best,
            "val_pred": self.val_pred.to_dict(orient="list"),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.history = state["history"]
        self.best = state["best"]
        self.val_pred = pd.DataFrame(state["val_pred"])


class Engine:
    """Everything shared by the runs of one process: config, device, codec, paths."""

    def __init__(
        self,
        cfg: TrainConfig,
        labels: LabelConfig,
        device: torch.device,
        study_paths: StudyPaths | None = None,
        photos_csv: Path | None = None,
        *,
        pretrained: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.paths = study_paths or StudyPaths()
        self.photos_csv = photos_csv
        self.pretrained = pretrained
        self.codec = YearCodec(labels.decades, cfg.regression, labels.min_year, labels.max_year)
        self.amp = cfg.amp_bf16 and device.type in ("mps", "cuda")

    # --- helpers --------------------------------------------------------------------

    def _autocast(self) -> contextlib.AbstractContextManager[Any]:
        if not self.amp:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)

    def _loader(
        self, files: list[str], *, train: bool, grayscale: bool = False, seed: int = 0
    ) -> BatchLoader:
        cfg = self.cfg
        transform: TrainTransform | EvalTransform
        if train:
            transform = TrainTransform(
                cfg.image_size,
                cfg.augment.crop_scale_min,
                cfg.augment.hflip,
                cfg.augment.grayscale_p if grayscale else 0.0,
            )
        else:
            transform = EvalTransform(cfg.image_size, grayscale=grayscale)
        return BatchLoader(
            files,
            transform,
            batch_size=cfg.batch_size if train else cfg.eval_batch_size,
            shuffle=train,
            seed=seed,
            threads=cfg.loader_threads,
            prefetch=cfg.prefetch_batches,
        )

    def _inputs(self, images: np.ndarray, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        return (x - mean) / std

    def _stats(self, model: YearModel) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = normalisation(model)
        shape = (1, 3, 1, 1)
        return (
            torch.tensor(mean, device=self.device).view(shape),
            torch.tensor(std, device=self.device).view(shape),
        )

    def _model(self, spec: RunSpec) -> tuple[YearModel, BackboneConfig]:
        bcfg = self.cfg.backbones[spec.backbone]
        model = build_model(bcfg, spec.head, self.codec.n_classes, pretrained=self.pretrained)
        configure_depth(model, bcfg, spec.depth)
        return model.to(self.device), bcfg

    def _loss(
        self, spec: RunSpec, out: torch.Tensor, years: torch.Tensor, decades: torch.Tensor
    ) -> torch.Tensor:
        out = out.float()
        if spec.head == "regression":
            target = self.codec.regression_target(years)
            return F.smooth_l1_loss(
                out.squeeze(-1), target, beta=self.cfg.regression.smooth_l1_beta
            )
        return F.cross_entropy(out, self.codec.class_target(decades))

    def _free(self) -> None:
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()

    @torch.no_grad()
    def predict(
        self,
        model: YearModel,
        files: list[str],
        decoders: tuple[Decoder, ...],
        *,
        grayscale: bool = False,
    ) -> dict[Decoder, np.ndarray]:
        """Predicted years for ``files`` (in order), one array per decoder."""
        model.eval()
        mean, std = self._stats(model)
        outs: dict[Decoder, list[np.ndarray]] = {d: [] for d in decoders}
        for batch in self._loader(files, train=False, grayscale=grayscale):
            with self._autocast():
                out = model(self._inputs(batch.images, mean, std))
            for d in decoders:
                outs[d].append(self.codec.decode(out, d).cpu().numpy())
        return {d: np.concatenate(v) for d, v in outs.items()}

    # --- training -------------------------------------------------------------------

    def train(self, spec: RunSpec, *, keep_best: bool) -> dict[str, Any]:
        """Train ``spec`` to completion (resuming if a checkpoint exists); return its record."""
        record_path = self.paths.run_json(spec.run_id)
        if record_path.exists():
            log.info("%s already finished", spec.run_id)
            return dict(json.loads(record_path.read_text(encoding="utf-8")))
        run = self._setup(spec)
        log.info(
            "%s: %d train images, %d steps/epoch, %d epochs, amp=%s",
            spec.run_id,
            len(run.train),
            len(run.loader),
            spec.epochs,
            self.amp,
        )
        for epoch in range(run.epochs_done, spec.epochs):
            loss, seconds = self._train_epoch(run, epoch)
            self._validate(run, epoch, loss, seconds, keep_best=keep_best)
            _save_torch(run.last_path, run.state_dict())
        record = {
            "run_id": spec.run_id,
            "spec": asdict(spec),
            "train_images": len(run.train),
            "steps_per_epoch": len(run.loader),
            "history": run.history,
            "best": run.best,
            "seconds": sum(h["train_seconds"] + h["val_seconds"] for h in run.history),
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        write_csv(self.paths.val_predictions(spec.run_id), run.val_pred)
        write_json(record_path, record)
        run.last_path.unlink(missing_ok=True)
        del run
        self._free()
        return record

    def _setup(self, spec: RunSpec) -> _Run:
        cfg = self.cfg
        seed = cfg.seed if spec.seed is None else spec.seed
        seed_everything(seed)
        train = stratified_subset(load_split("train", self.photos_csv), spec.train_fraction, seed)
        val = load_split("val", self.photos_csv)
        if spec.holdout_fold is not None:
            rob = cfg.robustness
            photos = load_photos(self.photos_csv)
            args = (photos, rob.holdout_source, rob.holdout_folds, spec.holdout_fold)
            train, val = without_fold(train, *args), without_fold(val, *args)
            log.info(
                "holdout fold %d: %d train, %d val photos", spec.holdout_fold, len(train), len(val)
            )
        model, bcfg = self._model(spec)
        optimiser = torch.optim.AdamW(
            param_groups(model, spec.lr, spec.head_lr, cfg.optimizer.weight_decay)
        )
        loader = self._loader(
            train["path"].tolist(), train=True, grayscale=spec.grayscale_aug, seed=seed
        )
        if len(loader) == 0:
            raise ValueError(f"{len(train)} training images is less than one batch")
        total = spec.epochs * len(loader)
        warmup = int(cfg.optimizer.warmup_fraction * total)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimiser, partial(lr_factor, total=total, warmup=warmup)
        )
        run = _Run(
            spec=spec,
            bcfg=bcfg,
            model=model,
            optimiser=optimiser,
            scheduler=scheduler,
            loader=loader,
            train=train,
            val=val,
            years=torch.tensor(train["year"].to_numpy(), dtype=torch.float32, device=self.device),
            decades=torch.tensor(train["decade"].to_numpy(), dtype=torch.long, device=self.device),
            stats=self._stats(model),
            last_path=self.paths.ckpt_dir(spec.run_id) / "last.pt",
            val_pred=pd.DataFrame({"id": val["id"], "year": val["year"]}),
        )
        if run.last_path.exists():
            run.load_state_dict(
                torch.load(run.last_path, map_location=self.device, weights_only=False)
            )
            log.info("%s resumed after epoch %d", spec.run_id, run.epochs_done)
        return run

    def _train_epoch(self, run: _Run, epoch: int) -> tuple[float, float]:
        """One pass over the training images; returns (mean loss, seconds)."""
        spec, cfg = run.spec, self.cfg
        run.loader.epoch = epoch
        set_train_mode(run.model, run.bcfg, spec.depth)
        trainable = [p for p in run.model.parameters() if p.requires_grad]
        loss_sum = torch.zeros((), device=self.device)
        started = time.perf_counter()
        steps = len(run.loader)
        for step, batch in enumerate(run.loader, start=1):
            idx = torch.from_numpy(batch.indices).to(self.device)
            with self._autocast():
                out = run.model(self._inputs(batch.images, *run.stats))
            loss = self._loss(spec, out, run.years[idx], run.decades[idx])
            run.optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.optimizer.grad_clip_norm)
            run.optimiser.step()
            run.scheduler.step()
            loss_sum += loss.detach()
            if step % _FINITE_CHECK_STEPS == 0 and not torch.isfinite(loss_sum):
                raise FloatingPointError(
                    f"{spec.run_id}: non-finite loss at epoch {epoch + 1} step {step}"
                )
            if step % _LOG_EVERY_STEPS == 0:
                rate = step * cfg.batch_size / (time.perf_counter() - started)
                mean_loss = loss_sum.item() / step
                log.info(
                    "epoch %d step %d/%d loss %.4f (%.0f img/s)",
                    epoch + 1,
                    step,
                    steps,
                    mean_loss,
                    rate,
                )
        loss_mean = loss_sum.item() / steps
        if not math.isfinite(loss_mean):
            raise FloatingPointError(f"{spec.run_id}: non-finite loss in epoch {epoch + 1}")
        return loss_mean, time.perf_counter() - started

    def _validate(
        self, run: _Run, epoch: int, loss: float, seconds: float, *, keep_best: bool
    ) -> None:
        """Score the epoch on val; keep each decoder's best predictions (and weights)."""
        spec = run.spec
        started = time.perf_counter()
        preds = self.predict(run.model, run.val["path"].tolist(), spec.decoders)
        scores = {d: metrics.summary(p, run.val["year"]) for d, p in preds.items()}
        run.history.append(
            {
                "epoch": epoch + 1,
                "train_loss": loss,
                "train_seconds": seconds,
                "val_seconds": time.perf_counter() - started,
                "val": scores,
            }
        )
        for d, pred in preds.items():
            if d not in run.best or scores[d]["mae"] < run.best[d]["mae"]:
                run.best[d] = {"epoch": epoch + 1, **scores[d]}
                run.val_pred[f"pred_{d}"] = pred
                if keep_best:
                    _save_torch(
                        self.paths.ckpt_dir(spec.run_id) / f"best-{d}.pt", run.model.state_dict()
                    )
        log.info(
            "%s epoch %d/%d: loss %.4f, %s (%.0fs)",
            spec.run_id,
            epoch + 1,
            spec.epochs,
            loss,
            ", ".join(f"{d} val MAE {scores[d]['mae']:.2f}" for d in spec.decoders),
            seconds,
        )

    # --- test -----------------------------------------------------------------------

    def test(self, run_id: str) -> dict[str, Any]:
        """Evaluate a finished final run on test, once (colour and grayscale)."""
        out_csv, out_json = self.paths.test_predictions(run_id), self.paths.test_metrics(run_id)
        if out_csv.exists() or out_json.exists():
            raise FileExistsError(
                f"{run_id} was already evaluated on test ({out_csv}); each final model is "
                "evaluated once. Delete its test outputs deliberately to re-run."
            )
        record = json.loads(self.paths.run_json(run_id).read_text(encoding="utf-8"))
        spec = RunSpec(**record["spec"])
        test = load_split("test", self.photos_csv)
        frame = test[["id", "year", "decade", "source"]].copy()
        report: dict[str, Any] = {"run_id": run_id}
        for d in spec.decoders:
            weights = self.paths.ckpt_dir(run_id) / f"best-{d}.pt"
            if not weights.exists():
                raise FileNotFoundError(
                    f"{weights} is missing; was {run_id} trained as a final run?"
                )
            model, _ = self._model(spec)
            model.load_state_dict(torch.load(weights, map_location=self.device, weights_only=True))
            for grayscale, suffix in ((False, ""), (True, "_gray")):
                pred = self.predict(model, test["path"].tolist(), (d,), grayscale=grayscale)[d]
                frame[f"pred_{d}{suffix}"] = pred
                _, low, high = metrics.bootstrap_ci(pred, test["year"], seed=self.cfg.seed)
                report[f"{d}{suffix}"] = {
                    **metrics.summary(pred, test["year"]),
                    "mae_ci95": [low, high],
                    "best_val_epoch": record["best"][d]["epoch"],
                }
            del model
            self._free()
        write_csv(out_csv, frame)
        write_json(out_json, report)
        return report

    # --- timing ---------------------------------------------------------------------

    def timing(
        self, depths: tuple[Depth, ...] = ("full", "last_block", "frozen")
    ) -> dict[str, Any]:
        """Measured train and eval throughput (img/s) per backbone and depth."""
        cfg = self.cfg
        train = load_split("train", self.photos_csv)
        files = train["path"].tolist()
        years = torch.tensor(train["year"].to_numpy(), dtype=torch.float32, device=self.device)
        decades = torch.tensor(train["decade"].to_numpy(), dtype=torch.long, device=self.device)
        n_steps = cfg.study.timing_warmup_steps + cfg.study.timing_steps
        result: dict[str, Any] = {}
        for name in cfg.backbones:
            result[name] = {}
            for depth in depths:
                lr = 0.0 if depth == "frozen" else 1e-5
                spec = RunSpec(name, "classification", depth, lr, 1e-3, 1, 1.0)
                model, bcfg = self._model(spec)
                mean, std = self._stats(model)
                optimiser = torch.optim.AdamW(param_groups(model, spec.lr, spec.head_lr, 0.0))
                set_train_mode(model, bcfg, depth)
                loader = self._loader(files[: n_steps * cfg.batch_size], train=True, seed=cfg.seed)
                started = 0.0
                for step, batch in enumerate(loader):
                    if step == cfg.study.timing_warmup_steps:
                        _sync(self.device)
                        started = time.perf_counter()
                    idx = torch.from_numpy(batch.indices).to(self.device)
                    with self._autocast():
                        out = model(self._inputs(batch.images, mean, std))
                    loss = self._loss(spec, out, years[idx], decades[idx])
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    optimiser.step()
                _sync(self.device)
                train_ips = (
                    cfg.study.timing_steps * cfg.batch_size / (time.perf_counter() - started)
                )
                entry = {"train_ips": train_ips}
                if depth == depths[0]:
                    eval_files = files[: 8 * cfg.eval_batch_size]
                    self.predict(model, eval_files[: cfg.eval_batch_size], spec.decoders)  # warm up
                    started = time.perf_counter()
                    self.predict(model, eval_files, spec.decoders)
                    result[name]["eval_ips"] = len(eval_files) / (time.perf_counter() - started)
                result[name][depth] = entry
                log.info("timing %s %s: %.0f train img/s", name, depth, train_ips)
                del model, optimiser
                self._free()
        write_json(self.paths.timing(), result)
        return result


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
