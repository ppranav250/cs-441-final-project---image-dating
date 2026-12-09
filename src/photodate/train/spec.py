"""What one training run is: a frozen, JSON-serialisable spec with a stable id."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal, cast

from photodate.config import Backbone

Head = Literal["regression", "classification"]
Depth = Literal["frozen", "last_block", "full"]
Decoder = Literal["regression", "argmax", "expected"]

DECODERS: dict[Head, tuple[Decoder, ...]] = {
    "regression": ("regression",),
    # One classifier, two ways to read a year off its decade probabilities.
    "classification": ("argmax", "expected"),
}


@dataclass(frozen=True)
class RunSpec:
    """Hyperparameters of one run. ``lr`` is the backbone lr (0 when frozen)."""

    backbone: Backbone
    head: Head
    depth: Depth
    lr: float
    head_lr: float
    epochs: int
    train_fraction: float
    grayscale_aug: bool = False
    seed: int | None = None  # None: the config seed
    holdout_fold: int | None = None  # train without this fold's archives

    def __post_init__(self) -> None:
        if self.head not in DECODERS:
            raise ValueError(f"unknown head {self.head!r}")
        if self.depth not in ("frozen", "last_block", "full"):
            raise ValueError(f"unknown depth {self.depth!r}")
        if (self.depth == "frozen") != (self.lr == 0):
            raise ValueError("lr must be 0 exactly when the backbone is frozen")
        if self.head_lr <= 0 or self.lr < 0 or self.epochs < 1:
            raise ValueError("learning rates must be positive and epochs >= 1")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("train_fraction must be in (0, 1]")
        if self.holdout_fold is not None and self.holdout_fold < 0:
            raise ValueError("holdout_fold must be >= 0")

    @property
    def run_id(self) -> str:
        """Readable, filesystem-safe and unique per spec.

        >>> RunSpec("resnet50", "regression", "full", 1e-4, 1e-3, 6, 1.0).run_id
        'resnet50-regression-full-lr1e-04-hlr1e-03-f1-e6'
        >>> RunSpec(
        ...     "resnet50", "regression", "full", 1e-4, 1e-3, 6, 1.0, seed=7, holdout_fold=1
        ... ).run_id
        'resnet50-regression-full-lr1e-04-hlr1e-03-f1-e6-s7-ho1'
        """
        parts = [
            self.backbone,
            self.head,
            self.depth,
            f"lr{self.lr:.0e}",
            f"hlr{self.head_lr:.0e}",
            f"f{self.train_fraction:g}",
            f"e{self.epochs}",
        ]
        if self.grayscale_aug:
            parts.append("gray")
        if self.seed is not None:
            parts.append(f"s{self.seed}")
        if self.holdout_fold is not None:
            parts.append(f"ho{self.holdout_fold}")
        return "-".join(parts).replace("+", "")

    @property
    def decoders(self) -> tuple[Decoder, ...]:
        return DECODERS[self.head]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> RunSpec:
        data = json.loads(text)
        return cls(**cast(dict[str, object], data))  # type: ignore[arg-type]
