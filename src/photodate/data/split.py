"""Grouped, decade-stratified train/val/test split of the de-duplicated pool.

Look-alike groups
-----------------
De-duplication (``photodate.data.dedup``) removes only copies of one
photograph (cosine above ``dedup.duplicate_threshold``). Distinct photos that
look alike (cosine above ``dedup.group_threshold``, e.g. consecutive plates of
one series) remain in the pool. Placing them in different splits would let a
model score well on val/test by recognising the series rather than dating the
photo, so ``lookalike_groups`` links every pair above ``group_threshold`` with
union-find, and each connected component (a singleton for most photos) is
assigned to a split as a whole.

Split rule
----------
Quotas are computed per decade from all photos of the decade (the pool is
combined across sources; source plays no part in the draw):

- ``n_test = min(test_per_decade_max, floor(test_max_fraction * n_decade))``.
  With a cap of 100 and a fraction of 0.25, decades with >= 300 photos get
  >= 75 test photos, decades with >= 400 get 100, and sparse decades keep 75%
  of their photos for training instead of spending them on evaluation.
- ``n_val = round(val_fraction * (n_decade - n_test))`` (half rounds up).

Assignment:

1. Groups with more than ``max_eval_group_size`` photos go to train, so a
   single series cannot fill a large share of a decade's val or test set.
2. The remaining groups are sorted by their smallest id and shuffled with a
   generator seeded from ``seed``, so the result depends only on the pool's
   contents, not on its row order.
3. Each group in that order goes to test if, for every decade ``d`` among its
   members, ``test_count[d] + members_in_d <= n_test[d]``; otherwise to val
   under the same check against ``n_val``; otherwise to train.

With singleton groups the quotas are met exactly; a decade whose remaining
quota is smaller than every remaining group ends below it, and the shortfall
is logged.

The leakage check (``check_leakage``) runs FAISS and therefore must run in a
torch-free process (see ``photodate.data.dedup``).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from photodate.data.dedup import UnionFind, find_near_duplicate_pairs

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
GROUP_COLUMNS = ("group_id", "group_size", "split")


def _round_half_up(x: float) -> int:
    # round(…, 9) absorbs float noise such as 0.1 * 25 = 2.5000000000000004.
    return math.floor(round(x, 9) + 0.5)


def split_sizes(
    n: int, *, test_cap: int, test_max_fraction: float, val_fraction: float
) -> tuple[int, int, int]:
    """``(n_train, n_val, n_test)`` quotas for a decade with ``n`` photos.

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


def lookalike_groups(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Connected-component label per element of ``0..n-1`` given linked pairs ``(i, j)``.

    Pass the pairs from ``find_near_duplicate_pairs(vectors, group_threshold)``.
    Labels are arbitrary integers; ``assign_splits`` renumbers them canonically.

    >>> lookalike_groups(5, np.array([0, 3]), np.array([3, 4])).tolist()
    [0, 1, 2, 0, 0]
    """
    uf = UnionFind(n)
    for a, b in zip(np.asarray(i).tolist(), np.asarray(j).tolist(), strict=True):
        uf.union(int(a), int(b))
    return uf.labels()


def assign_splits(
    pool: pd.DataFrame,
    groups: np.ndarray,
    *,
    seed: int,
    test_cap: int,
    test_max_fraction: float,
    val_fraction: float,
    max_eval_group_size: int,
) -> pd.DataFrame:
    """``group_id``, ``group_size`` and ``split`` per row of ``pool``, index-aligned.

    ``groups`` holds a look-alike group label per row of ``pool`` (positionally
    aligned; see ``lookalike_groups``). ``group_id`` is the group's rank when
    groups are ordered by their smallest id, so it does not depend on row order
    or on the input labels.
    """
    if pool["id"].duplicated().any():
        raise ValueError("pool ids must be unique")
    groups = np.asarray(groups)
    if groups.shape != (len(pool),):
        raise ValueError(f"{len(pool)} pool rows but groups has shape {groups.shape}")
    if max_eval_group_size < 1:
        raise ValueError("max_eval_group_size must be >= 1")

    ids = pool["id"].to_numpy(dtype=str)
    decades = pool["decade"].to_numpy(dtype=np.int64)
    min_id = pd.Series(ids).groupby(groups).transform("min").to_numpy(dtype=str)
    keys = np.unique(min_id)  # sorted: group_id k <-> k-th smallest group key
    group_id = np.searchsorted(keys, min_id).astype(np.int64)
    group_size = np.bincount(group_id, minlength=len(keys))[group_id]

    test_left: dict[int, int] = {}
    val_left: dict[int, int] = {}
    for decade, n in Counter(decades.tolist()).items():
        _, n_val, n_test = split_sizes(
            n, test_cap=test_cap, test_max_fraction=test_max_fraction, val_fraction=val_fraction
        )
        test_left[decade], val_left[decade] = n_test, n_val
    quotas = {d: (val_left[d], test_left[d]) for d in sorted(test_left)}

    split = np.full(len(pool), "train", dtype=object)
    members_of = pd.Series(np.arange(len(pool))).groupby(group_id).indices
    order = np.random.default_rng(seed).permutation(len(keys))
    for g in order.tolist():
        members = members_of[g]
        if len(members) > max_eval_group_size:
            continue
        need = Counter(decades[members].tolist())
        for name, left in (("test", test_left), ("val", val_left)):
            if all(left[d] >= k for d, k in need.items()):
                for d, k in need.items():
                    left[d] -= k
                split[members] = name
                break

    for decade, (n_val, n_test) in quotas.items():
        if test_left[decade] or val_left[decade]:
            log.warning(
                "%ds below quota: test %d/%d (short %d), val %d/%d (short %d)",
                decade,
                n_test - test_left[decade],
                n_test,
                test_left[decade],
                n_val - val_left[decade],
                n_val,
                val_left[decade],
            )
    return pd.DataFrame(
        {"group_id": group_id, "group_size": group_size, "split": split}, index=pool.index
    )


def apply_split(
    pool: pd.DataFrame,
    groups: np.ndarray,
    *,
    seed: int,
    test_cap: int,
    test_max_fraction: float,
    val_fraction: float,
    max_eval_group_size: int,
) -> pd.DataFrame:
    """``pool`` sorted by id with ``group_id``, ``group_size`` and ``split`` appended."""
    assigned = assign_splits(
        pool,
        groups,
        seed=seed,
        test_cap=test_cap,
        test_max_fraction=test_max_fraction,
        val_fraction=val_fraction,
        max_eval_group_size=max_eval_group_size,
    )
    photos = pd.concat([pool.drop(columns=list(GROUP_COLUMNS), errors="ignore"), assigned], axis=1)
    return photos.sort_values("id", kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class GroupStats:
    multi_groups: int  # groups with more than one photo
    multi_photos: int  # photos in those groups
    largest: list[int]  # largest group sizes, descending
    forced_train_groups: int  # groups larger than max_eval_group_size
    forced_train_photos: int

    def describe(self) -> str:
        return (
            f"look-alike groups with >1 photo: {self.multi_groups} "
            f"({self.multi_photos} photos); largest sizes: {self.largest}; "
            f"forced to train (size > max_eval_group_size): {self.forced_train_photos} photos "
            f"in {self.forced_train_groups} groups"
        )


def group_stats(photos: pd.DataFrame, max_eval_group_size: int, top: int = 5) -> GroupStats:
    """Summary of the look-alike groups in a split frame (``group_id``, ``group_size``)."""
    sizes = photos.groupby("group_id")["group_size"].first()
    multi = sizes[sizes > 1]
    forced = sizes[sizes > max_eval_group_size]
    return GroupStats(
        multi_groups=len(multi),
        multi_photos=int(multi.sum()),
        largest=sorted(multi.astype(int).tolist(), reverse=True)[:top],
        forced_train_groups=len(forced),
        forced_train_photos=int(forced.sum()),
    )


class LeakageError(RuntimeError):
    """A photo, or a look-alike of it, appears in more than one split."""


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
            f"{len(self.near_pairs)} cross-split look-alike pairs, "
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
    """Find cross-split leakage: repeated ids, shared sha256, look-alike pairs.

    ``vectors`` (L2-normalised) must be row-aligned with ``photos``. Every pair
    with cosine > ``threshold`` (``dedup.group_threshold``) is checked, so
    train-val, train-test and val-test leakage are all caught. Uses FAISS: call
    from a torch-free process.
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
