"""Tests for the per-image pixel statistics and their resumable cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter

from photodate.baselines import image_stats
from photodate.baselines.image_stats import FEATURES
from photodate.baselines.image_stats import image_stats as stats_of


def _checkerboard(size: int = 32, cell: int = 1) -> Image.Image:
    yy, xx = np.indices((size, size))
    board = (((yy // cell) + (xx // cell)) % 2 * 255).astype(np.uint8)
    return Image.fromarray(board).convert("RGB")


def test_every_feature_is_returned_as_float() -> None:
    s = stats_of(_checkerboard())
    assert tuple(s) == FEATURES
    assert all(isinstance(v, float) and np.isfinite(v) for v in s.values())


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_gray_image_has_no_colour(mode: str) -> None:
    gray = _checkerboard().convert(mode)
    s = stats_of(gray)
    assert s["colourfulness"] == pytest.approx(0.0, abs=1e-9)
    assert s["saturation_mean"] == pytest.approx(0.0, abs=1e-9)
    assert s["saturation_std"] == pytest.approx(0.0, abs=1e-9)
    assert s["warmth"] == pytest.approx(0.0, abs=1e-9)


def test_uniform_image_has_no_contrast_or_texture() -> None:
    s = stats_of(Image.new("RGB", (30, 20), (200, 120, 60)))
    assert s["brightness_std"] == 0.0
    assert s["dynamic_range"] == 0.0
    assert s["sharpness"] == 0.0
    assert s["entropy"] == 0.0
    assert s["aspect_ratio"] == pytest.approx(1.5)
    assert s["saturation_std"] == pytest.approx(0.0, abs=1e-9)
    assert s["saturation_mean"] == pytest.approx((200 - 60) / 200, abs=0.01)


def test_colourful_image_scores_higher_than_gray() -> None:
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    arr[:, :8] = (255, 0, 0)
    arr[:, 8:] = (0, 0, 255)
    assert stats_of(Image.fromarray(arr))["colourfulness"] > 100.0


def test_warmth_sign_follows_red_minus_blue() -> None:
    sepia = stats_of(Image.new("RGB", (8, 8), (112, 66, 20)))
    cool = stats_of(Image.new("RGB", (8, 8), (20, 66, 112)))
    assert sepia["warmth"] == pytest.approx((112 - 20) / 255)
    assert cool["warmth"] == pytest.approx(-(112 - 20) / 255)


def test_blur_lowers_sharpness() -> None:
    sharp = _checkerboard(64, cell=2)
    blurred = sharp.filter(ImageFilter.GaussianBlur(2))
    assert stats_of(sharp)["sharpness"] > 10 * stats_of(blurred)["sharpness"]


def test_two_level_image_has_one_bit_of_entropy_and_full_range() -> None:
    s = stats_of(_checkerboard())
    assert s["entropy"] == pytest.approx(1.0)
    assert s["dynamic_range"] == pytest.approx(1.0)
    assert s["brightness_mean"] == pytest.approx(0.5)
    assert s["brightness_std"] == pytest.approx(0.5)


def test_laplacian_of_a_linear_ramp_is_zero() -> None:
    ramp = np.add.outer(np.arange(10.0), 2 * np.arange(12.0))
    assert image_stats.laplacian_variance(ramp) == pytest.approx(0.0)
    assert image_stats.laplacian_variance(np.ones((2, 9))) == 0.0
    with pytest.raises(ValueError, match="2-D"):
        image_stats.laplacian_variance(np.ones(5))


# --- cache --------------------------------------------------------------------


def _write_images(tmp_path: Path, n: int) -> tuple[list[str], list[Path]]:
    ids, files = [], []
    for i in range(n):
        path = tmp_path / "img" / f"p{i}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12 + i, 10), (10 * i, 100, 200 - 10 * i)).save(path)
        ids.append(f"p{i}")
        files.append(path)
    return ids, files


def _load(ids: list[str], files: list[Path], cache: Path, **kwargs: int) -> pd.DataFrame:
    opts = {"workers": 1, "chunksize": 2, "checkpoint_every": 2, **kwargs}
    return image_stats.load_image_stats(ids, files, cache_file=cache, progress=False, **opts)


def test_cache_returns_rows_in_request_order_and_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids, files = _write_images(tmp_path, 5)
    cache = tmp_path / "cache" / "image_stats.csv"
    first = _load(ids, files, cache)
    assert first.index.tolist() == ids
    assert list(first.columns) == list(FEATURES)
    assert first.loc["p3", "aspect_ratio"] == pytest.approx(15 / 10)
    assert pd.read_csv(cache).columns.tolist() == ["id", *FEATURES]

    def boom(path: str) -> dict[str, float]:
        raise AssertionError(f"recomputed {path}")

    monkeypatch.setattr(image_stats, "stats_for_file", boom)
    order = [4, 0, 2]
    again = _load([ids[i] for i in order], [files[i] for i in order], cache)
    pd.testing.assert_frame_equal(again, first.iloc[order])


def test_interrupted_run_keeps_checkpointed_rows(tmp_path: Path) -> None:
    ids, files = _write_images(tmp_path, 4)
    files[3].write_bytes(b"not a jpeg")
    cache = tmp_path / "image_stats.csv"
    with pytest.raises(OSError):
        _load(ids, files, cache, checkpoint_every=1)
    assert sorted(pd.read_csv(cache)["id"]) == ids[:3]

    _write_images(tmp_path, 4)  # repair the broken file
    result = _load(ids, files, cache)
    assert result.index.tolist() == ids
    assert len(pd.read_csv(cache)) == 4


def test_outdated_cache_layout_is_recomputed(tmp_path: Path) -> None:
    ids, files = _write_images(tmp_path, 2)
    cache = tmp_path / "image_stats.csv"
    pd.DataFrame({"id": ids, "old_feature": [1.0, 2.0]}).to_csv(cache, index=False)
    result = _load(ids, files, cache)
    assert list(result.columns) == list(FEATURES)
    assert pd.read_csv(cache).columns.tolist() == ["id", *FEATURES]


def test_process_pool_matches_in_process(tmp_path: Path) -> None:
    ids, files = _write_images(tmp_path, 6)
    serial = _load(ids, files, tmp_path / "a.csv", workers=1)
    pooled = _load(ids, files, tmp_path / "b.csv", workers=2)
    pd.testing.assert_frame_equal(serial, pooled)


def test_rejects_bad_requests(tmp_path: Path) -> None:
    ids, files = _write_images(tmp_path, 2)
    with pytest.raises(ValueError, match="ids but"):
        _load(ids, files[:1], tmp_path / "c.csv")
    with pytest.raises(ValueError, match="not unique"):
        _load([ids[0], ids[0]], files, tmp_path / "c.csv")
