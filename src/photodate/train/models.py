"""Backbone + head models, freezing depth, parameter groups and year decoders."""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import timm
import torch
from torch import nn

from photodate.config import BackboneConfig, RegressionConfig
from photodate.train.spec import Decoder, Depth, Head


class YearModel(nn.Module):
    """A timm backbone (pooled features) followed by a linear head."""

    def __init__(self, backbone: nn.Module, num_features: int, out_features: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(num_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def build_model(
    cfg: BackboneConfig, head: Head, n_classes: int, *, pretrained: bool = True
) -> YearModel:
    backbone = timm.create_model(cfg.timm_name, pretrained=pretrained, num_classes=0)
    out = 1 if head == "regression" else n_classes
    return YearModel(backbone, cast(int, backbone.num_features), out)


def normalisation(model: YearModel) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The backbone's pretraining mean and std (ImageNet or CLIP)."""
    pcfg = getattr(model.backbone, "pretrained_cfg", {}) or {}
    mean = tuple(float(v) for v in pcfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in pcfg.get("std", (0.229, 0.224, 0.225)))
    return mean, std


def trainable_backbone_modules(
    model: YearModel, cfg: BackboneConfig, depth: Depth
) -> list[nn.Module]:
    if depth == "full":
        return [model.backbone]
    if depth == "last_block":
        return [model.backbone.get_submodule(name) for name in cfg.last_block]
    return []


def configure_depth(model: YearModel, cfg: BackboneConfig, depth: Depth) -> None:
    """Freeze everything except the head and the modules ``depth`` trains."""
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    for module in trainable_backbone_modules(model, cfg, depth):
        module.requires_grad_(True)


def set_train_mode(model: YearModel, cfg: BackboneConfig, depth: Depth) -> None:
    """``train()`` for trained parts; frozen parts stay in eval mode (fixed BN stats)."""
    model.eval()
    model.head.train()
    for module in trainable_backbone_modules(model, cfg, depth):
        module.train()


def _decay_split(
    params: Iterable[tuple[str, nn.Parameter]],
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for _, p in params:
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return decay, no_decay


def param_groups(
    model: YearModel, lr: float, head_lr: float, weight_decay: float
) -> list[dict[str, object]]:
    """AdamW groups: backbone vs head lr; no weight decay on biases and norm weights."""
    groups: list[dict[str, object]] = []
    for params, group_lr in (
        (model.backbone.named_parameters(), lr),
        (model.head.named_parameters(), head_lr),
    ):
        decay, no_decay = _decay_split(params)
        if decay:
            groups.append({"params": decay, "lr": group_lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": group_lr, "weight_decay": 0.0})
    if not groups:
        raise ValueError("model has no trainable parameters")
    return groups


class YearCodec:
    """Converts labels to training targets and model outputs to predicted years."""

    def __init__(
        self, decades: list[int], regression: RegressionConfig, min_year: int, max_year: int
    ) -> None:
        self.decades = decades
        self.center = regression.center_year
        self.scale = regression.scale_years
        self.min_year = float(min_year)
        self.max_year = float(max_year)
        self._midpoints = torch.tensor([d + 4.5 for d in decades], dtype=torch.float32)

    @property
    def n_classes(self) -> int:
        return len(self.decades)

    def regression_target(self, years: torch.Tensor) -> torch.Tensor:
        return (years - self.center) / self.scale

    def class_target(self, decades: torch.Tensor) -> torch.Tensor:
        first = self.decades[0]
        return ((decades - first) // 10).long()

    def decode(self, outputs: torch.Tensor, decoder: Decoder) -> torch.Tensor:
        """Predicted years (float32, clipped to the label range)."""
        outputs = outputs.float()
        if decoder == "regression":
            years = outputs.squeeze(-1) * self.scale + self.center
        elif decoder == "argmax":
            years = self._midpoints.to(outputs.device)[outputs.argmax(dim=-1)]
        else:
            probs = outputs.softmax(dim=-1)
            years = probs @ self._midpoints.to(outputs.device)
        return years.clamp(self.min_year, self.max_year)
