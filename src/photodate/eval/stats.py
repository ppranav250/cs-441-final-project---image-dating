"""Paired bootstrap tests between two models scored on the same test photos.

Every headline metric is a mean of a per-photo score (absolute error, within
±10 years, decade correct), so the difference between two models is the mean
of per-photo score differences. Resampling photos with replacement and taking
that mean gives the bootstrap distribution of the difference; both models see
the same resampled photos, which is what makes the test paired.

The two-sided p-value centres the bootstrap distribution on zero (Efron &
Tibshirani 1993, ch. 16): ``p = (1 + #{|d* - d| >= |d|}) / (B + 1)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from photodate.eval.metrics import WITHIN_YEARS, ArrayLike, _pair, decade_of

PerPhoto = Callable[[np.ndarray, np.ndarray], np.ndarray]


def abs_error(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.abs(pred - true)


def within_hit(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return (np.abs(pred - true) <= WITHIN_YEARS).astype(np.float64)


def decade_hit(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return (decade_of(pred) == decade_of(true)).astype(np.float64)


# Metric name -> per-photo score whose mean is that metric (see eval.metrics.summary).
PER_PHOTO: dict[str, PerPhoto] = {
    "mae": abs_error,
    "within10": within_hit,
    "decade_acc": decade_hit,
}


@dataclass(frozen=True)
class PairedResult:
    """Model A minus model B on one metric, over ``n`` shared photos."""

    metric: str
    n: int
    a: float
    b: float
    diff: float
    low: float
    high: float
    p_value: float


def paired_bootstrap(
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    true: ArrayLike,
    metric: str = "mae",
    *,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> PairedResult:
    """Difference ``metric(A) - metric(B)`` with a percentile CI and a two-sided p-value.

    >>> r = paired_bootstrap([1900, 1910, 1920], [1905, 1915, 1925], [1900, 1910, 1920])
    >>> r.a, r.b, r.diff
    (0.0, 5.0, -5.0)
    >>> r.p_value < 0.01
    True
    """
    a, t = _pair(pred_a, true)
    b, _ = _pair(pred_b, true)
    score = PER_PHOTO[metric]
    sa, sb = score(a, t), score(b, t)
    d = sa - sb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_resamples, d.size))
    boot = d[idx].mean(axis=1)
    diff = float(d.mean())
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(boot, [alpha, 1.0 - alpha])
    extreme = int(np.sum(np.abs(boot - diff) >= abs(diff)))
    return PairedResult(
        metric=metric,
        n=int(d.size),
        a=float(sa.mean()),
        b=float(sb.mean()),
        diff=diff,
        low=float(low),
        high=float(high),
        p_value=(1 + extreme) / (n_resamples + 1),
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise error control), in input order.

    >>> holm([0.01, 0.04, 0.03])
    [0.03, 0.06, 0.06]
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return [round(float(x), 12) for x in adjusted]
