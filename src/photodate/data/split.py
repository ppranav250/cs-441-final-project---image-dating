"""Random, decade-stratified train/val/test split of the de-duplicated pool.

Split rule, applied to each decade independently (the pool is combined across
sources; source plays no part in the draw):

- ``n_test = min(test_per_decade_max, floor(test_max_fraction * n_decade))``.
  With a cap of 100 and a fraction of 0.25, decades with >= 300 photos get
  >= 75 test photos, decades with >= 400 get 100, and sparse decades keep 75%
  of their photos for training instead of spending them on evaluation.
- ``n_val = round(val_fraction * (n_decade - n_test))`` (half rounds up).
- Everything else is train.

Each decade is shuffled with its own generator seeded from ``(seed, decade)``
over its ids in sorted order, so the split is deterministic given the pool and
adding photos to one decade never reshuffles another.

The leakage check (``check_leakage``) runs FAISS and therefore must run in a
torch-free process (see ``photodate.data.dedup``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from photodate.data.dedup import find_near_duplicate_pairs

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def _round_half_up(x: float) -> int:
    # round(…, 9) absorbs float noise such as 0.1 * 25 = 2.5000000000000004.
    return math.floor(round(x, 9) + 0.5)


def split_sizes(
    n: int, *, test_cap: int, test_max_fraction: float, val_fraction: float
) -> tuple[int, int, int]:
    """``(n_train, n_val, n_test)`` for a decade with ``n`` photos.

    >>> split_sizes(1000, test_cap=100, test_max_fraction=0.25, val_fraction=0.1)
    (810, 90, 100)
    >>> split_sizes(300, test_cap=100, test_max_fraction=0.25, val_fraction=0.1)
    (202, 23, 75)
    >>> split_sizes(10, test_cap=100, test_max_fraction=0.25, val_fraction=0.1)
    (7, 1, 2)
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    n_test = min(test_cap, math.floor(round(test_max_fraction * n, 9)))
    n_val = _round_half_up(val_fraction * (n - n_test))
    return n - n_test - n_val, n_val, n_test


def assign_splits(
    pool: pd.DataFrame,
    *,
    seed: int,
    test_cap: int,
    test_max_fraction: float,
    val_fraction: float,
) -> pd.Series:
    """Split label (``train``/``val``/``test``) per row of ``pool``, index-aligned."""
    if pool["id"].duplicated().any():
        raise ValueError("pool ids must be unique")
    out = pd.Series("", index=pool.index, dtype=object, name="split")
    for decade, group in pool.groupby("decade", sort=True):
        ordered = group.sort_values("id", kind="stable").index.to_numpy()
        rng = np.random.default_rng([seed, int(str(decade))])
        shuffled = ordered[rng.permutation(len(ordered))]
        _, n_val, n_test = split_sizes(
            len(ordered),
            test_cap=test_cap,
            test_max_fraction=test_max_fraction,
            val_fraction=val_fraction,
        )
        out.loc[shuffled[:n_test]] = "test"
        out.loc[shuffled[n_test : n_test + n_val]] = "val"
        out.loc[shuffled[n_test + n_val :]] = "train"
    return out


def apply_split(
    pool: pd.DataFrame,
    *,
    seed: int,
    test_cap: int,
    test_max_fraction: float,
    val_fraction: float,
) -> pd.DataFrame:
    """``pool`` sorted by id with a ``split`` column appended."""
    split = assign_splits(
        pool,
        seed=seed,
        test_cap=test_cap,
        test_max_fraction=test_max_fraction,
        val_fraction=val_fraction,
    )
    photos = pool.assign(split=split)
    return photos.sort_values("id", kind="stable").reset_index(drop=True)


class LeakageError(RuntimeError):
    """A photo (or a near-duplicate of it) appears in more than one split."""


@dataclass(frozen=True)
class LeakageReport:
    near_pairs: pd.DataFrame  # id_a, split_a, id_b, split_b, cosine (cross-split only)
    shared_sha256: pd.DataFrame  # sha256, splits
    duplicate_ids: list[str]

    @property
    def ok(self) -> bool:
        return self.near_pairs.empty and self.shared_sha256.empty and not self.duplicate_ids

    def describe(self, limit: int = 10) -> str:
        lines = [
            f"{len(self.near_pairs)} cross-split near-duplicate pairs, "
            f"{len(self.shared_sha256)} sha256 values in more than one split, "
            f"{len(self.duplicate_ids)} repeated ids"
        ]
        if not self.near_pairs.empty:
            lines.append(self.near_pairs.head(limit).to_string(index=False))
        if not self.shared_sha256.empty:
            lines.append(self.shared_sha256.head(limit).to_string(index=False))
        if self.duplicate_ids:
            lines.append(f"repeated ids: {self.duplicate_ids[:limit]}")
        return "\n".join(lines)


def check_leakage(photos: pd.DataFrame, vectors: np.ndarray, threshold: float) -> LeakageReport:
    """Find cross-split leakage: repeated ids, shared sha256, near-duplicate pairs.

    ``vectors`` (L2-normalised) must be row-aligned with ``photos``. Every pair
    with cosine > ``threshold`` is checked, so train-val, train-test and
    val-test leakage are all caught. Uses FAISS: call from a torch-free process.
    """
    photos = photos.reset_index(drop=True)
    if len(vectors) != len(photos):
        raise ValueError(f"{len(photos)} photos but {len(vectors)} vectors")
    duplicate_ids = sorted(set(photos.loc[photos["id"].duplicated(), "id"]))

    n_splits = photos.groupby("sha256")["split"].nunique()
    shared = photos[photos["sha256"].isin(n_splits.index[n_splits > 1])]
    shared_sha256 = (
        shared.groupby("sha256")["split"]
        .agg(lambda s: "/".join(sorted(set(s))))
        .rename("splits")
        .reset_index()
    )

    i, j, sims = find_near_duplicate_pairs(vectors, threshold)
    split = photos["split"].to_numpy(dtype=str)
    ids = photos["id"].to_numpy(dtype=str)
    cross = split[i] != split[j]
    near_pairs = pd.DataFrame(
        {
            "id_a": ids[i[cross]],
            "split_a": split[i[cross]],
            "id_b": ids[j[cross]],
            "split_b": split[j[cross]],
            "cosine": np.round(sims[cross].astype(np.float64), 4),
        }
    )
    return LeakageReport(near_pairs, shared_sha256, duplicate_ids)


def assert_no_leakage(photos: pd.DataFrame, vectors: np.ndarray, threshold: float) -> None:
    """Raise ``LeakageError`` describing every violation, if any."""
    report = check_leakage(photos, vectors, threshold)
    if not report.ok:
        raise LeakageError("split leakage detected:\n" + report.describe())
    log.info("leakage check passed (%d photos, cosine threshold %.3f)", len(photos), threshold)


def split_summary(photos: pd.DataFrame) -> pd.DataFrame:
    """Counts per (decade, source): columns decade, source, train, val, test, total."""
    counts = photos.pivot_table(
        index=["decade", "source"], columns="split", values="id", aggfunc="count", fill_value=0
    ).reindex(columns=list(SPLITS), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts.columns.name = None
    return counts.astype(np.int64).reset_index()


def format_split_table(summary: pd.DataFrame) -> str:
    """Decade rows x split columns (all sources combined), with a total row."""
    if summary.empty:
        return "(no photos)"
    by_decade = summary.groupby("decade")[[*SPLITS, "total"]].sum()
    by_decade.index = [f"{d}s" for d in by_decade.index]
    by_decade.loc["total"] = by_decade.sum()
    by_source = summary.groupby("source")[[*SPLITS, "total"]].sum()
    return f"{by_decade.to_string()}\n\nBy source:\n{by_source.to_string()}"


def decades_below_target(summary: pd.DataFrame, test_min: int) -> dict[int, int]:
    """Decades whose test count is below ``test_min``: ``{decade: n_test}``."""
    tests = summary.groupby("decade")["test"].sum()
    return {int(str(d)): int(n) for d, n in tests.items() if n < test_min}
