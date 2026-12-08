"""Which test photos the human baseline shows, and in what order.

The draw is deterministic and stratified by decade: every decade gets
``n // n_decades`` photos, and the remaining ``n % n_decades`` go to decades
chosen at random without repeats (one extra photo each). The presentation
order is then shuffled so decades are interleaved. Rows are sorted by id
first, so the result does not depend on the row order of ``photos.csv``.

The sample is persisted to ``sample.csv`` (columns ``order, photo_id``; order
is 0-based and equals the index the web page uses) the first time and reused
afterwards, so a restart never changes which photos are shown.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from photodate.data.dedup import read_records_csv, write_csv_atomic

log = logging.getLogger(__name__)

SAMPLE_COLUMNS = ("order", "photo_id")
TEST_SPLIT = "test"


class SampleError(ValueError):
    """The sample cannot be drawn, or the persisted one is unusable."""


def load_test_photos(photos_csv: Path) -> pd.DataFrame:
    """Test-split rows of ``photos.csv`` (columns ``id, source, decade``), sorted by id."""
    photos = read_records_csv(photos_csv)
    test = photos.loc[photos["split"] == TEST_SPLIT, ["id", "source", "decade"]]
    if test.empty:
        raise SampleError(f"{photos_csv} has no rows with split == {TEST_SPLIT!r}")
    if test["id"].duplicated().any():
        raise SampleError(f"{photos_csv} repeats photo ids in the test split")
    return test.sort_values("id", kind="stable").reset_index(drop=True)


def decade_quotas(n: int, decades: Sequence[int], rng: np.random.Generator) -> dict[int, int]:
    """Photos per decade: ``n // len(decades)`` each, plus one for ``n % len(decades)``
    decades chosen by ``rng`` without repeats.

    >>> quotas = decade_quotas(100, range(1860, 2000, 10), np.random.default_rng(0))
    >>> sum(quotas.values()), sorted(set(quotas.values()))
    (100, [7, 8])
    """
    if n < 1 or not decades:
        raise SampleError("need n >= 1 and at least one decade")
    ordered = sorted(decades)
    base, extra = divmod(n, len(ordered))
    quotas = dict.fromkeys(ordered, base)
    for decade in rng.choice(ordered, size=extra, replace=False):
        quotas[int(decade)] += 1
    return quotas


def draw_sample(test: pd.DataFrame, n: int, seed: int, decades: Sequence[int]) -> list[str]:
    """Photo ids to show, in presentation order (see the module docstring).

    ``test`` needs columns ``id`` and ``decade``; its row order is irrelevant.
    """
    rng = np.random.default_rng(seed)
    quotas = decade_quotas(n, decades, rng)
    ordered = test.sort_values("id", kind="stable")
    chosen: list[str] = []
    for decade, quota in quotas.items():  # ascending decades: fixed rng call order
        pool = ordered.loc[ordered["decade"] == decade, "id"].to_numpy()
        if len(pool) < quota:
            raise SampleError(
                f"decade {decade}s has {len(pool)} test photos, fewer than its quota of {quota}"
            )
        chosen.extend(str(x) for x in rng.choice(pool, size=quota, replace=False))
    return [chosen[i] for i in rng.permutation(len(chosen))]


def write_sample(photo_ids: Sequence[str], path: Path) -> None:
    frame = pd.DataFrame({"order": range(len(photo_ids)), "photo_id": list(photo_ids)})
    write_csv_atomic(frame, path)


def read_sample(path: Path) -> list[str]:
    """Photo ids of a persisted sample, by order; raises ``SampleError`` if malformed."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != SAMPLE_COLUMNS:
        raise SampleError(f"{path}: expected columns {SAMPLE_COLUMNS}, got {tuple(frame.columns)}")
    if frame.empty:
        raise SampleError(f"{path} is empty")
    if frame["order"].tolist() != [str(i) for i in range(len(frame))]:
        raise SampleError(f"{path}: 'order' must be 0, 1, 2, ... in row order")
    if frame["photo_id"].duplicated().any() or (frame["photo_id"] == "").any():
        raise SampleError(f"{path}: photo ids must be unique and non-empty")
    return frame["photo_id"].tolist()


def load_or_create_sample(
    test: pd.DataFrame, path: Path, n: int, seed: int, decades: Sequence[int]
) -> list[str]:
    """Reuse the sample at ``path`` if present, else draw it and save it there.

    A persisted sample must still be valid: ``n`` photos, all in the current
    test split. Otherwise this fails rather than silently changing the sample.
    """
    if not path.exists():
        drawn = draw_sample(test, n, seed, decades)
        write_sample(drawn, path)
        log.info("drew %d test photos; saved the sample to %s", len(drawn), path)
        return drawn
    sample = read_sample(path)
    hint = f"delete {path.parent} to draw a new sample and start over"
    if len(sample) != n:
        raise SampleError(f"{path} has {len(sample)} photos but n_photos is {n}; {hint}")
    missing = sorted(set(sample) - set(test["id"]))
    if missing:
        raise SampleError(
            f"{path} no longer matches the test split: {len(missing)} of its photos are "
            f"not test photos in photos.csv (e.g. {missing[0]}); {hint}"
        )
    return sample
