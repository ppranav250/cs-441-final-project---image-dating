"""Tests for the human-baseline config and photo sample."""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from photodate import paths
from photodate.config import HumanBaselineConfig, load_data_config, load_human_baseline_config
from photodate.human.sampling import (
    SampleError,
    decade_quotas,
    draw_sample,
    load_or_create_sample,
    load_test_photos,
    read_sample,
    write_sample,
)

DECADES = list(range(1860, 2000, 10))
CONFIG: dict[str, Any] = {"n_photos": 100, "seed": 441, "host": "127.0.0.1", "port": 8441}


def make_test_split(per_decade: int = 100) -> pd.DataFrame:
    rows = [
        {"id": f"src_{decade}_{k:03d}", "source": "src", "decade": decade}
        for decade in DECADES
        for k in range(per_decade)
    ]
    return pd.DataFrame(rows)


def decade_of(test: pd.DataFrame) -> dict[str, int]:
    return dict(zip(test["id"], test["decade"], strict=True))


# --- config ---------------------------------------------------------------------------


def test_shipped_config_is_valid() -> None:
    cfg = load_human_baseline_config()
    assert cfg.n_photos == 100
    assert cfg.seed == 441
    assert (cfg.host, cfg.port) == ("127.0.0.1", 8441)
    labels = load_data_config().labels
    assert (labels.min_year, labels.max_year) == (1860, 1999)


@pytest.mark.parametrize(
    ("key", "value"),
    [("host", "0.0.0.0"), ("host", "localhost"), ("port", 0), ("port", 70000), ("n_photos", 0)],
)
def test_config_rejects_bad_values(key: str, value: object) -> None:
    with pytest.raises(ValidationError, match=key):
        HumanBaselineConfig(**{**CONFIG, key: value})


def test_config_is_strict_and_frozen() -> None:
    with pytest.raises(ValidationError, match="extra"):
        HumanBaselineConfig(**{**CONFIG, "reset": True})
    cfg = HumanBaselineConfig(**CONFIG)
    with pytest.raises(ValidationError):
        cfg.port = 1  # type: ignore[misc]


def test_sample_paths_live_under_results() -> None:
    assert paths.HUMAN_BASELINE_DIR == paths.RESULTS_DIR / "human_baseline"
    assert paths.human_sample_path().name == "sample.csv"
    assert paths.human_guesses_path(Path("x")) == Path("x") / "guesses.csv"


# --- drawing --------------------------------------------------------------------------


def test_quotas_spread_the_remainder_over_distinct_decades() -> None:
    quotas = decade_quotas(100, DECADES, np.random.default_rng(0))
    assert list(quotas) == DECADES
    assert sum(quotas.values()) == 100
    assert Counter(quotas.values()) == {7: 12, 8: 2}


def test_quotas_with_fewer_photos_than_decades() -> None:
    quotas = decade_quotas(5, DECADES, np.random.default_rng(1))
    assert Counter(quotas.values()) == {0: 9, 1: 5}


def test_draw_is_stratified_by_decade() -> None:
    test = make_test_split()
    sample = draw_sample(test, 100, 441, DECADES)
    assert len(sample) == len(set(sample)) == 100
    counts = Counter(decade_of(test)[i] for i in sample)
    assert set(counts) == set(DECADES)
    assert Counter(counts.values()) == {7: 12, 8: 2}


def test_draw_is_deterministic_and_seed_dependent() -> None:
    test = make_test_split()
    assert draw_sample(test, 100, 441, DECADES) == draw_sample(test, 100, 441, DECADES)
    assert draw_sample(test, 100, 441, DECADES) != draw_sample(test, 100, 442, DECADES)


def test_draw_is_independent_of_row_order() -> None:
    test = make_test_split()
    shuffled = test.sample(frac=1.0, random_state=7).reset_index(drop=True)
    assert not shuffled["id"].equals(test["id"])
    assert draw_sample(shuffled, 100, 441, DECADES) == draw_sample(test, 100, 441, DECADES)


def test_presentation_order_interleaves_decades() -> None:
    test = make_test_split()
    decades = [decade_of(test)[i] for i in draw_sample(test, 100, 441, DECADES)]
    assert decades != sorted(decades)
    # Grouped by decade there would be only 13 changes between neighbours.
    assert sum(a != b for a, b in itertools.pairwise(decades)) > 50


def test_draw_fails_when_a_decade_is_short() -> None:
    test = make_test_split()
    short = test[~((test["decade"] == 1900) & (test.index % 100 >= 5))]
    with pytest.raises(SampleError, match="1900s has 5 test photos"):
        draw_sample(short, 100, 441, DECADES)


# --- persistence ----------------------------------------------------------------------


def test_sample_is_saved_then_reused(tmp_path: Path) -> None:
    test = make_test_split()
    path = tmp_path / "hb" / "sample.csv"
    first = load_or_create_sample(test, path, 100, 441, DECADES)
    assert path.read_text(encoding="utf-8").splitlines()[:2] == ["order,photo_id", f"0,{first[0]}"]
    assert read_sample(path) == first
    # A later run reuses the file, even if the seed would now draw differently.
    assert load_or_create_sample(test, path, 100, 999, DECADES) == first


def test_saved_sample_must_still_be_in_the_test_split(tmp_path: Path) -> None:
    test = make_test_split()
    path = tmp_path / "sample.csv"
    sample = load_or_create_sample(test, path, 100, 441, DECADES)
    changed = test[test["id"] != sample[3]]
    with pytest.raises(SampleError, match="no longer matches the test split"):
        load_or_create_sample(changed, path, 100, 441, DECADES)


def test_saved_sample_must_have_n_photos(tmp_path: Path) -> None:
    test = make_test_split()
    path = tmp_path / "sample.csv"
    load_or_create_sample(test, path, 100, 441, DECADES)
    with pytest.raises(SampleError, match="has 100 photos but n_photos is 50"):
        load_or_create_sample(test, path, 50, 441, DECADES)


@pytest.mark.parametrize(
    "text",
    [
        "order,id\n0,a\n",
        "order,photo_id\n",
        "order,photo_id\n1,a\n0,b\n",
        "order,photo_id\n0,a\n1,a\n",
        "order,photo_id\n0,\n",
    ],
)
def test_malformed_sample_is_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "sample.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SampleError):
        read_sample(path)


def test_write_sample_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    write_sample(["b", "a", "c"], path)
    assert read_sample(path) == ["b", "a", "c"]


def test_load_test_photos_keeps_only_test_rows_sorted(tmp_path: Path) -> None:
    path = tmp_path / "photos.csv"
    pd.DataFrame(
        {
            "id": ["c", "a", "b", "d"],
            "source": ["loc", "wikimedia", "loc", "loc"],
            "decade": [1900, 1860, 1990, 1950],
            "split": ["test", "test", "train", "test"],
        }
    ).to_csv(path, index=False)
    test = load_test_photos(path)
    assert test["id"].tolist() == ["a", "c", "d"]
    assert list(test.columns) == ["id", "source", "decade"]


def test_load_test_photos_requires_test_rows(tmp_path: Path) -> None:
    path = tmp_path / "photos.csv"
    pd.DataFrame({"id": ["a"], "source": ["loc"], "decade": [1900], "split": ["train"]}).to_csv(
        path, index=False
    )
    with pytest.raises(SampleError, match="no rows with split == 'test'"):
        load_test_photos(path)
