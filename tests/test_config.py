"""Tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from photodate.config import DedupConfig, SplitConfig, load_data_config
from photodate.paths import CONFIG_DIR

DEDUP: dict[str, Any] = {
    "clip_model": "ViT-B-32",
    "clip_pretrained": "openai",
    "duplicate_threshold": 0.98,
    "group_threshold": 0.95,
    "batch_size": 128,
}
SPLIT: dict[str, Any] = {
    "test_per_decade_max": 100,
    "test_per_decade_min": 75,
    "test_max_fraction": 0.25,
    "val_fraction": 0.1,
    "max_eval_group_size": 5,
}


def test_shipped_config_is_valid() -> None:
    cfg = load_data_config()
    assert cfg.dedup.group_threshold <= cfg.dedup.duplicate_threshold
    assert cfg.split.max_eval_group_size >= 1


def test_dedup_thresholds_may_be_equal() -> None:
    cfg = DedupConfig(**{**DEDUP, "group_threshold": 0.98})
    assert cfg.group_threshold == cfg.duplicate_threshold


def test_group_threshold_above_duplicate_threshold_is_rejected() -> None:
    with pytest.raises(ValidationError, match="group_threshold must be <= "):
        DedupConfig(**{**DEDUP, "group_threshold": 0.99})


@pytest.mark.parametrize("key", ["duplicate_threshold", "group_threshold"])
@pytest.mark.parametrize("value", [0.0, 1.01])
def test_thresholds_must_be_cosines(key: str, value: float) -> None:
    with pytest.raises(ValidationError):
        DedupConfig(**{**DEDUP, key: value})


def test_old_cosine_threshold_key_is_rejected() -> None:
    with pytest.raises(ValidationError, match="cosine_threshold"):
        DedupConfig(**{**DEDUP, "cosine_threshold": 0.95})


def test_max_eval_group_size_must_be_positive() -> None:
    assert SplitConfig(**SPLIT).max_eval_group_size == 5
    with pytest.raises(ValidationError):
        SplitConfig(**{**SPLIT, "max_eval_group_size": 0})
    missing = {k: v for k, v in SPLIT.items() if k != "max_eval_group_size"}
    with pytest.raises(ValidationError, match="max_eval_group_size"):
        SplitConfig(**missing)


def test_load_rejects_inverted_thresholds_in_yaml(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG_DIR / "data.yaml").read_text(encoding="utf-8"))
    data["dedup"]["group_threshold"] = 0.99
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError, match="group_threshold"):
        load_data_config(path)
