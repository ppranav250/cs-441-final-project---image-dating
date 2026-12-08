from __future__ import annotations

import pytest
import torch

from photodate.config import load_data_config, load_train_config
from photodate.train.models import (
    YearCodec,
    build_model,
    configure_depth,
    param_groups,
    set_train_mode,
)

CFG = load_train_config()
LABELS = load_data_config().labels


@pytest.fixture(scope="module", params=sorted(CFG.backbones))
def backbone(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _trainable(model: torch.nn.Module) -> set[str]:
    return {n for n, p in model.named_parameters() if p.requires_grad}


def test_depths_train_the_intended_parameters(backbone: str) -> None:
    bcfg = CFG.backbones[backbone]  # type: ignore[index]
    model = build_model(bcfg, "classification", len(LABELS.decades), pretrained=False)
    configure_depth(model, bcfg, "frozen")
    assert _trainable(model) == {"head.weight", "head.bias"}
    configure_depth(model, bcfg, "last_block")
    last = _trainable(model) - {"head.weight", "head.bias"}
    assert last and all(
        n.startswith(tuple(f"backbone.{m}." for m in bcfg.last_block)) for n in last
    )
    configure_depth(model, bcfg, "full")
    assert _trainable(model) == {n for n, _ in model.named_parameters()}


def test_frozen_batchnorm_stays_in_eval_mode() -> None:
    bcfg = CFG.backbones["resnet50"]
    model = build_model(bcfg, "regression", 14, pretrained=False)
    configure_depth(model, bcfg, "last_block")
    set_train_mode(model, bcfg, "last_block")
    assert not model.backbone.get_submodule("bn1").training
    assert model.backbone.get_submodule("layer4").training and model.head.training


def test_no_weight_decay_on_biases_and_norms() -> None:
    bcfg = CFG.backbones["resnet50"]
    model = build_model(bcfg, "regression", 14, pretrained=False)
    configure_depth(model, bcfg, "full")
    groups = param_groups(model, 1e-4, 1e-3, 0.05)
    for group in groups:
        params = group["params"]
        assert isinstance(params, list)
        assert all((p.ndim <= 1) == (group["weight_decay"] == 0.0) for p in params)
    assert {g["lr"] for g in groups} == {1e-4, 1e-3}


def test_codec_round_trips_and_decodes() -> None:
    codec = YearCodec(LABELS.decades, CFG.regression, LABELS.min_year, LABELS.max_year)
    years = torch.tensor([1860.0, 1930.0, 1999.0])
    target = codec.regression_target(years)
    assert torch.allclose(codec.decode(target.unsqueeze(-1), "regression"), years)
    assert codec.class_target(torch.tensor([1860, 1990])).tolist() == [0, 13]
    logits = torch.full((1, 14), -1e4)
    logits[0, 3] = 0.0  # all mass on the 1890s
    assert codec.decode(logits, "argmax").item() == pytest.approx(1894.5)
    assert codec.decode(logits, "expected").item() == pytest.approx(1894.5)
    uniform = torch.zeros(1, 14)
    assert codec.decode(uniform, "expected").item() == pytest.approx(1929.5)
    assert codec.decode(torch.tensor([[10.0]]), "regression").item() == LABELS.max_year
