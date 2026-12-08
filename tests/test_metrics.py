from __future__ import annotations

import numpy as np
import pytest

from photodate.eval import metrics


def test_summary_values() -> None:
    pred = [1900.0, 1925.0, 1869.5, 1990.0]
    true = [1905.0, 1910.0, 1861.0, 1999.0]
    s = metrics.summary(pred, true)
    assert s["mae"] == pytest.approx((5 + 15 + 8.5 + 9) / 4)
    assert s["within10"] == pytest.approx(0.75)
    assert s["decade_acc"] == pytest.approx(0.75)  # 1900/1910 differ; rest agree


def test_decade_clipping() -> None:
    assert metrics.decade_of([1850, 2010]).tolist() == [1860, 1990]


@pytest.mark.parametrize(
    ("pred", "true"),
    [([1900.0], [1900.0, 1901.0]), ([], []), ([np.nan], [1900.0]), ([[1900.0]], [[1900.0]])],
)
def test_rejects_bad_input(pred: list[float], true: list[float]) -> None:
    with pytest.raises(ValueError):
        metrics.mae(pred, true)


def test_bootstrap_ci_brackets_estimate_and_is_seeded() -> None:
    rng = np.random.default_rng(1)
    true = rng.uniform(1860, 2000, 300)
    pred = true + rng.normal(0, 15, 300)
    est, low, high = metrics.bootstrap_ci(pred, true, n_resamples=500, seed=3)
    assert low < est < high
    assert metrics.bootstrap_ci(pred, true, n_resamples=500, seed=3) == (est, low, high)
