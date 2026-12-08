"""Year-estimation metrics (numpy only, so any stage can import them).

All functions take predicted and true years as 1-D array-likes of equal length.
The decade of a year ``y`` is ``floor(y / 10) * 10``; predicted decades are
clipped to the label range so a prediction of 1858 counts as the 1860s.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

ArrayLike = npt.ArrayLike
WITHIN_YEARS = 10


def _pair(pred: ArrayLike, true: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    if p.ndim != 1 or p.shape != t.shape:
        raise ValueError(f"expected two 1-D arrays of equal length, got {p.shape} and {t.shape}")
    if p.size == 0:
        raise ValueError("cannot score an empty set of predictions")
    if not (np.isfinite(p).all() and np.isfinite(t).all()):
        raise ValueError("predictions and labels must be finite")
    return p, t


def decade_of(years: ArrayLike, min_decade: int = 1860, max_decade: int = 1990) -> np.ndarray:
    """Decade start year of each year, clipped to ``[min_decade, max_decade]``.

    >>> decade_of([1858.0, 1869.9, 1870.0, 2004.0]).tolist()
    [1860, 1860, 1870, 1990]
    """
    y = np.asarray(years, dtype=np.float64)
    return np.clip(np.floor(y / 10.0) * 10, min_decade, max_decade).astype(np.int64)


def mae(pred: ArrayLike, true: ArrayLike) -> float:
    """Mean absolute error in years.

    >>> mae([1900, 1910], [1905, 1905])
    5.0
    """
    p, t = _pair(pred, true)
    return float(np.mean(np.abs(p - t)))


def within(pred: ArrayLike, true: ArrayLike, years: float = WITHIN_YEARS) -> float:
    """Fraction of predictions within ``years`` of the label (inclusive).

    >>> within([1900, 1920], [1910, 1900])
    0.5
    """
    p, t = _pair(pred, true)
    return float(np.mean(np.abs(p - t) <= years))


def decade_accuracy(pred: ArrayLike, true: ArrayLike) -> float:
    """Fraction of predictions in the same decade as the label.

    >>> decade_accuracy([1869.9, 1870.0], [1861, 1861])
    0.5
    """
    p, t = _pair(pred, true)
    return float(np.mean(decade_of(p) == decade_of(t)))


def summary(pred: ArrayLike, true: ArrayLike) -> dict[str, float]:
    """The three headline metrics: ``mae``, ``within10`` and ``decade_acc``."""
    return {
        "mae": mae(pred, true),
        "within10": within(pred, true),
        "decade_acc": decade_accuracy(pred, true),
    }


def bootstrap_ci(
    pred: ArrayLike,
    true: ArrayLike,
    metric: Callable[[np.ndarray, np.ndarray], float] = mae,
    *,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """``(estimate, low, high)``: percentile bootstrap interval over photos."""
    p, t = _pair(pred, true)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, p.size, size=(n_resamples, p.size))
    stats = np.array([metric(p[i], t[i]) for i in idx])
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(stats, [alpha, 1.0 - alpha])
    return metric(p, t), float(low), float(high)
