from __future__ import annotations

import numpy as np
import pytest

from photodate.eval import metrics
from photodate.eval.stats import holm, paired_bootstrap


def _data(seed: int = 0, n: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true = rng.uniform(1860, 2000, n)
    return true + rng.normal(0, 8, n), true + rng.normal(0, 12, n), true


def test_values_match_unpaired_metrics() -> None:
    a, b, t = _data()
    for metric, fn in (
        ("mae", metrics.mae),
        ("within10", metrics.within),
        ("decade_acc", metrics.decade_accuracy),
    ):
        r = paired_bootstrap(a, b, t, metric, n_resamples=200)
        assert r.a == pytest.approx(fn(a, t))
        assert r.b == pytest.approx(fn(b, t))
        assert r.diff == pytest.approx(r.a - r.b)
        assert r.n == t.size


def test_clear_difference_is_significant_and_ci_brackets_it() -> None:
    a, b, t = _data()
    r = paired_bootstrap(a, b, t, n_resamples=2000, seed=1)
    assert r.low < r.diff < r.high < 0
    assert r.p_value < 0.01


def test_identical_models_give_p_one() -> None:
    a, _, t = _data()
    r = paired_bootstrap(a, a, t, n_resamples=500)
    assert (r.diff, r.low, r.high, r.p_value) == (0.0, 0.0, 0.0, 1.0)


def test_false_positive_rate_is_near_level() -> None:
    """Under the null (two equally good models) about 5% of tests reject at 0.05."""
    rng = np.random.default_rng(5)
    rejections = 0
    trials = 200
    for i in range(trials):
        t = rng.uniform(1860, 2000, 200)
        a = t + rng.normal(0, 10, 200)
        b = t + rng.normal(0, 10, 200)
        rejections += paired_bootstrap(a, b, t, n_resamples=400, seed=i).p_value < 0.05
    assert 0.01 <= rejections / trials <= 0.10


def test_seeded_and_rejects_mismatched_lengths() -> None:
    a, b, t = _data()
    assert paired_bootstrap(a, b, t, n_resamples=300, seed=4) == paired_bootstrap(
        a, b, t, n_resamples=300, seed=4
    )
    with pytest.raises(ValueError):
        paired_bootstrap(a[:-1], b, t)


def test_holm() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([0.2]) == pytest.approx([0.2])
    p = np.random.default_rng(0).uniform(0, 0.1, 10)
    adjusted = np.array(holm(p.tolist()))
    assert (adjusted >= p).all()
    order = np.argsort(p)
    assert (np.diff(adjusted[order]) >= 0).all()
