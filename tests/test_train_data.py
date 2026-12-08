from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from photodate.train.data import BatchLoader, EvalTransform, TrainTransform, stratified_subset


def _table(n_per_decade: int = 40) -> pd.DataFrame:
    decades = np.repeat(np.arange(1860, 2000, 10), n_per_decade)
    return pd.DataFrame({"id": [f"p{i}" for i in range(len(decades))], "decade": decades})


def test_subsets_are_stratified_and_nested() -> None:
    table = _table()
    small, mid = stratified_subset(table, 0.1, 7), stratified_subset(table, 0.5, 7)
    assert set(small["id"]) <= set(mid["id"])
    assert (small.groupby("decade").size() == 4).all()
    assert len(stratified_subset(table, 1.0, 7)) == len(table)
    assert stratified_subset(table, 0.1, 8)["id"].tolist() != small["id"].tolist()
    with pytest.raises(ValueError):
        stratified_subset(table, 0.0, 7)


@pytest.fixture
def image_file(tmp_path: Path) -> str:
    rng = np.random.default_rng(0)
    path = tmp_path / "x.jpg"
    Image.fromarray(rng.integers(0, 255, (256, 340, 3), dtype=np.uint8)).save(path)
    return str(path)


def test_train_transform_is_deterministic_per_seed(image_file: str) -> None:
    t = TrainTransform(64, 0.5, hflip=True, grayscale_p=0.0)
    a = t(image_file, np.random.default_rng([1, 2, 3]))
    b = t(image_file, np.random.default_rng([1, 2, 3]))
    c = t(image_file, np.random.default_rng([1, 2, 4]))
    assert a.shape == (64, 64, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_crop_box_stays_inside_the_image() -> None:
    t = TrainTransform(64, 0.5, hflip=False, grayscale_p=0.0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        x0, y0, x1, y1 = t.crop_box(340, 256, rng)
        assert 0 <= x0 < x1 <= 340 and 0 <= y0 < y1 <= 256


def test_grayscale_makes_channels_equal(image_file: str) -> None:
    out = TrainTransform(32, 1.0, hflip=False, grayscale_p=1.0)(
        image_file, np.random.default_rng(0)
    )
    assert np.array_equal(out[..., 0], out[..., 1]) and np.array_equal(out[..., 1], out[..., 2])
    gray = EvalTransform(32, grayscale=True)(image_file)
    assert gray.shape == (32, 32, 3) and np.array_equal(gray[..., 0], gray[..., 2])


@pytest.mark.parametrize("threads", [1, 3])
def test_eval_loader_keeps_order_and_covers_everything(image_file: str, threads: int) -> None:
    files = [image_file] * 10
    loader = BatchLoader(
        files, EvalTransform(16), batch_size=4, shuffle=False, seed=0, threads=threads, prefetch=2
    )
    batches = list(loader)
    assert len(loader) == 3 and [len(b.indices) for b in batches] == [4, 4, 2]
    assert np.concatenate([b.indices for b in batches]).tolist() == list(range(10))


def test_train_loader_is_reproducible_and_drops_partial_batch(image_file: str) -> None:
    def epoch_pixels(threads: int, epoch: int) -> list[np.ndarray]:
        loader = BatchLoader(
            [image_file] * 10,
            TrainTransform(16, 0.5, hflip=True, grayscale_p=0.5),
            batch_size=4,
            shuffle=True,
            seed=5,
            threads=threads,
            prefetch=3,
        )
        loader.epoch = epoch
        return [b.images for b in loader]

    one, many = epoch_pixels(1, 0), epoch_pixels(4, 0)
    assert len(one) == 2  # 10 // 4
    assert all(np.array_equal(a, b) for a, b in zip(one, many, strict=True))
    assert not all(np.array_equal(a, b) for a, b in zip(one, epoch_pixels(1, 1), strict=True))
