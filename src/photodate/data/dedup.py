"""Merge per-source metadata into one de-duplicated pool.

Only copies of the same photograph are removed here: byte-identical files and
pairs whose CLIP cosine is above ``dedup.duplicate_threshold``. Distinct photos
that merely look alike (cosine above ``dedup.group_threshold`` but not above
``duplicate_threshold``, e.g. consecutive plates of one series) stay in the
pool; ``photodate.data.split`` keeps each such group inside one split.

Pipeline (``scripts/03_dedup.py``):

1. ``load_source_records``: read every ``metadata/sources/*.csv``; drop
   malformed rows (e.g. a half-written last line of a CSV that a downloader is
   still appending to), repeated ids, and rows whose label disagrees with
   ``label_from_interval`` (the single label policy).
2. ``drop_missing_images``: drop rows whose JPEG is not on disk.
3. Embeddings come from ``photodate.data.embeddings`` (computed in a separate
   process; see below).
4. ``find_near_duplicate_pairs``: FAISS ``IndexFlatIP`` range search over
   L2-normalised embeddings returns every pair with cosine **strictly greater**
   than a threshold (exact brute force, no approximation). De-duplication
   calls it with ``duplicate_threshold``.
5. ``resolve_clusters``: greedy, non-transitive de-duplication. Two photos
   are duplicates if they share a sha256 or their cosine is above
   ``duplicate_threshold``. Photos are visited in **priority** order: narrowest
   interval (``year_max - year_min``), then largest source resolution
   (``source_width * source_height``), then smallest id. A visited photo that
   is not yet assigned is kept as a star centre, and every unassigned
   duplicate of it becomes a member of its star and is removed. Hence every
   removed photo is a duplicate of the photo kept in its place, and no two
   kept photos are duplicates of each other. Duplicate links are not chained:
   in a chain A~B~C where A and C are not duplicates, keeping A removes B only,
   and C is then kept. (Union-find chaining would merge long series of
   distinct but similar photos into one cluster and delete all but one.)

   **Label conflict**, per star: let ``S = labels.max_range_span``. The star's
   label intervals can be reconciled with one window of ``S`` years iff
   ``max(year_min) - min(year_max) <= S``. Otherwise the copies carry
   contradictory dates, none is trustworthy, and the centre and all members
   are dropped.

FAISS and torch must never share a process (each bundles its own OpenMP
runtime; initialising both aborts the interpreter on macOS). This module and
everything it imports are torch-free; ``_import_faiss`` refuses to load FAISS
if torch is already loaded, turning a hard crash into a clear error.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from photodate import paths
from photodate.config import LabelConfig
from photodate.data.dates import YearInterval, label_from_interval
from photodate.data.schema import PhotoRecord

log = logging.getLogger(__name__)

INT_COLUMNS = (
    "year_min",
    "year_max",
    "decade",
    "width",
    "height",
    "source_width",
    "source_height",
)
FLOAT_COLUMNS = ("year",)
POOL_COLUMNS = (*PhotoRecord.COLUMNS, "cluster_id", "cluster_size")
DUPLICATE_COLUMNS = ("dropped_id", "kept_id", "cluster_id", "cosine", "reason")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class DropReason(StrEnum):
    EXACT = "exact"  # same sha256 as the kept photo
    NEAR = "near"  # cosine above duplicate_threshold to the kept photo
    LABEL_CONFLICT = "label_conflict"  # whole star dropped: dates contradict


# --- FAISS (torch-free process only) -----------------------------------------


def _import_faiss() -> ModuleType:
    """Import FAISS, refusing if torch is loaded in this process."""
    if "torch" in sys.modules:
        raise RuntimeError(
            "refusing to use FAISS in a process that has imported torch: faiss-cpu and torch "
            "each bundle an OpenMP runtime and initialising both aborts the interpreter "
            "(OMP Error #15). Run FAISS code in a torch-free process; compute embeddings "
            "with photodate.data.embeddings.update_cache_isolated()."
        )
    import faiss  # noqa: PLC0415 - lazy so importing this module never loads OpenMP

    return faiss


def find_near_duplicate_pairs(
    vectors: np.ndarray, threshold: float, *, query_batch: int = 4096
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs ``(i, j)``, ``i < j``, with ``vectors[i] @ vectors[j] > threshold``.

    ``vectors`` must be L2-normalised, so the inner product is the cosine.
    Returns ``(i, j, cosine)`` arrays sorted by ``(i, j)``. Queries run in
    batches to bound the memory of the range-search result.
    """
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {x.shape}")
    empty = (np.array([], np.int64), np.array([], np.int64), np.array([], np.float32))
    if len(x) < 2:
        return empty
    faiss = _import_faiss()
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    sims: list[np.ndarray] = []
    for start in range(0, len(x), query_batch):
        lims, dist, labels = index.range_search(x[start : start + query_batch], float(threshold))
        counts = np.diff(lims.astype(np.int64))  # lims is uint64
        query = start + np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        upper = labels > query  # drop self-matches and the mirrored (j, i) copy
        rows.append(query[upper])
        cols.append(labels[upper].astype(np.int64))
        sims.append(dist[upper].astype(np.float32))
    i, j, s = np.concatenate(rows), np.concatenate(cols), np.concatenate(sims)
    order = np.lexsort((j, i))
    return i[order], j[order], s[order]


# --- loading -------------------------------------------------------------------


@dataclass
class LoadReport:
    files: list[str] = field(default_factory=list)
    rows_read: int = 0
    malformed: int = 0
    duplicate_id: int = 0
    invalid_label: int = 0


def coerce_record_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse numeric columns of a string-typed record frame; unparseable -> NaN."""
    out = frame.copy()
    for col in (*INT_COLUMNS, *FLOAT_COLUMNS):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def read_records_csv(path: Path) -> pd.DataFrame:
    """Read a CSV of ``PhotoRecord`` columns (plus extras) with correct dtypes.

    Use for files this pipeline wrote itself (pool.csv, photos.csv), which are
    known to be complete.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = coerce_record_types(frame)
    for col in (*INT_COLUMNS, "cluster_id", "cluster_size", "group_id", "group_size"):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col]).astype(np.int64)
    return frame


def _label_is_valid(row: pd.Series, cfg: LabelConfig) -> bool:
    label, _ = label_from_interval(YearInterval(int(row.year_min), int(row.year_max)), cfg)
    return label is not None and label.year == row.year and label.decade == row.decade


def load_source_records(sources_dir: Path, cfg: LabelConfig) -> tuple[pd.DataFrame, LoadReport]:
    """Concatenate ``sources_dir/*.csv`` into one validated frame, sorted by id."""
    report = LoadReport()
    frames: list[pd.DataFrame] = []
    for path in sorted(sources_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, on_bad_lines="skip")
        missing = set(PhotoRecord.COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"{path} lacks PhotoRecord columns {sorted(missing)}")
        report.files.append(path.name)
        report.rows_read += len(frame)
        frames.append(frame.loc[:, list(PhotoRecord.COLUMNS)])
    if not frames:
        return _empty_records(), report

    raw = pd.concat(frames, ignore_index=True)
    records = coerce_record_types(raw)
    ok = records[[*INT_COLUMNS, *FLOAT_COLUMNS]].notna().all(axis=1)
    ok &= records["sha256"].fillna("").str.fullmatch(_SHA256_RE.pattern)
    ok &= records["id"].fillna("").str.len().gt(0) & records["source"].fillna("").str.len().gt(0)
    report.malformed = int((~ok).sum())
    records = records.loc[ok].copy()
    for col in INT_COLUMNS:
        records[col] = records[col].astype(np.int64)

    dup = records.duplicated("id", keep="first")
    report.duplicate_id = int(dup.sum())
    records = records.loc[~dup]

    valid = records.apply(_label_is_valid, axis=1, cfg=cfg).astype(bool)
    report.invalid_label = int((~valid).sum())
    records = records.loc[valid]

    for name, count in (
        ("malformed", report.malformed),
        ("duplicate-id", report.duplicate_id),
        ("invalid-label", report.invalid_label),
    ):
        if count:
            log.warning("dropped %d %s rows", count, name)
    return records.sort_values("id", kind="stable").reset_index(drop=True), report


def _empty_records() -> pd.DataFrame:
    frame = pd.DataFrame({col: pd.Series(dtype=str) for col in PhotoRecord.COLUMNS})
    for col in INT_COLUMNS:
        frame[col] = frame[col].astype(np.int64)
    frame["year"] = frame["year"].astype(np.float64)
    return frame


def image_paths(records: pd.DataFrame) -> list[Path]:
    """Processed-JPEG path of each row (``paths.image_path``)."""
    return [paths.image_path(s, i) for s, i in zip(records["source"], records["id"], strict=True)]


def drop_missing_images(records: pd.DataFrame) -> tuple[pd.DataFrame, Counter[str]]:
    """Keep rows whose image file exists; count the rest per source."""
    exists = np.array([p.is_file() for p in image_paths(records)], dtype=bool)
    missing = Counter(records.loc[~exists, "source"].tolist())
    if missing:
        log.warning("dropped %d rows with no image: %s", sum(missing.values()), dict(missing))
    return records.loc[exists].reset_index(drop=True), missing


# --- clustering -------------------------------------------------------------------


class UnionFind:
    """Disjoint sets over ``0..n-1`` with path halving and union by size."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def labels(self) -> np.ndarray:
        """Component label per element, numbered 0.. in order of each component's first element."""
        first_seen: dict[int, int] = {}
        roots = (self.find(x) for x in range(len(self.parent)))
        return np.array([first_seen.setdefault(r, len(first_seen)) for r in roots], dtype=np.int64)


def label_conflict(year_min: Iterable[int], year_max: Iterable[int], max_disagreement: int) -> bool:
    """True if no window of ``max_disagreement`` years meets every interval.

    >>> label_conflict([1920, 1925], [1920, 1925], 5)  # 1920 vs 1925: within 5 years
    False
    >>> label_conflict([1920, 1926], [1920, 1926], 5)
    True
    >>> label_conflict([1910, 1918], [1915, 1918], 5)  # 1910-15 vs 1918: gap of 3
    False
    """
    return max(year_min) - min(year_max) > max_disagreement


def _priority_key(records: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "span": records["year_max"] - records["year_min"],
            "neg_area": -(records["source_width"] * records["source_height"]),
            "id": records["id"],
        },
        index=records.index,
    )


def priority_order(records: pd.DataFrame) -> pd.Index:
    """Index labels of ``records`` from most to least preferred photo to keep.

    Narrowest label interval first, then most source pixels, then smallest id.
    """
    return _priority_key(records).sort_values(["span", "neg_area", "id"], kind="stable").index


def select_representative(cluster: pd.DataFrame) -> Any:
    """Index label of the row to keep: narrowest interval, most pixels, then id."""
    return priority_order(cluster)[0]


def duplicate_stars(n: int, neighbours: list[set[int]], order: Iterable[int]) -> np.ndarray:
    """Star centre per element after greedy, non-transitive de-duplication.

    Visits elements in ``order``; an unassigned element becomes a centre and
    claims every unassigned element in ``neighbours[centre]``. Returns
    ``centre[k]`` (``centre[k] == k`` for kept elements).

    >>> chain = [{1}, {0, 2}, {1}]  # 0~1~2, 0 and 2 not linked
    >>> duplicate_stars(3, chain, [0, 1, 2]).tolist()
    [0, 0, 2]
    >>> duplicate_stars(3, chain, [1, 0, 2]).tolist()
    [1, 1, 1]
    """
    centre = np.full(n, -1, dtype=np.int64)
    for x in order:
        if centre[x] >= 0:
            continue
        centre[x] = x
        for y in neighbours[x]:
            if centre[y] < 0:
                centre[y] = x
    return centre


@dataclass
class DedupResult:
    pool: pd.DataFrame  # POOL_COLUMNS
    duplicates: pd.DataFrame  # DUPLICATE_COLUMNS
    cluster_sizes: Counter[int]  # star size -> number of stars (size >= 2)
    conflict_clusters: int


def resolve_clusters(
    records: pd.DataFrame,
    vectors: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    max_label_disagreement: int,
) -> DedupResult:
    """Remove duplicates greedily and keep one trustworthy photo per star.

    ``records`` must be positionally aligned with ``vectors`` (row ``k`` <->
    ``vectors[k]``), and ``pairs`` index into that order. ``pairs`` are the
    near-duplicate pairs (cosine above ``dedup.duplicate_threshold``); rows
    with the same sha256 are duplicates as well. See the module docstring for
    the algorithm. ``cluster_id`` numbers stars by the id of their kept photo;
    ``cluster_size`` counts the kept photo plus its removed members.
    """
    records = records.reset_index(drop=True)
    n = len(records)
    if len(vectors) != n:
        raise ValueError(f"{n} records but {len(vectors)} vectors")
    if records["id"].duplicated().any():
        raise ValueError("record ids must be unique")
    neighbours: list[set[int]] = [set() for _ in range(n)]
    for positions in records.groupby("sha256", sort=False).indices.values():
        same = [int(k) for k in positions]
        if len(same) > 1:
            for m in same:
                neighbours[m].update(k for k in same if k != m)
    for a, b in zip(pairs[0].tolist(), pairs[1].tolist(), strict=True):
        if a != b:
            neighbours[a].add(b)
            neighbours[b].add(a)
    centre = duplicate_stars(n, neighbours, priority_order(records).tolist())

    ids = records["id"].to_numpy(dtype=str)
    shas = records["sha256"].to_numpy(dtype=str)
    centres = np.flatnonzero(centre == np.arange(n))
    label = np.searchsorted(np.sort(ids[centres]), ids[centre]).astype(np.int64)
    sizes = np.bincount(label, minlength=len(centres))

    keep = centre == np.arange(n)
    dropped: list[dict[str, Any]] = []
    cluster_sizes: Counter[int] = Counter()
    conflicts = 0
    members_of = pd.Series(np.arange(n)).groupby(centre).indices
    for c in centres[sizes[label[centres]] >= 2].tolist():
        members = [int(m) for m in members_of[c] if m != c]
        cluster_sizes[len(members) + 1] += 1
        sims = vectors[members] @ vectors[c]
        star = records.iloc[[c, *members]]
        if label_conflict(star["year_min"], star["year_max"], max_label_disagreement):
            conflicts += 1
            keep[c] = False
            star_cosines = [(c, float(sims.max())), *zip(members, sims.tolist(), strict=True)]
            for member, cosine in star_cosines:
                dropped.append(
                    {
                        "dropped_id": ids[member],
                        "kept_id": "",
                        "cluster_id": label[c],
                        "cosine": cosine,
                        "reason": DropReason.LABEL_CONFLICT.value,
                    }
                )
            continue
        for member, cosine in zip(members, sims.tolist(), strict=True):
            exact = shas[member] == shas[c]
            dropped.append(
                {
                    "dropped_id": ids[member],
                    "kept_id": ids[c],
                    "cluster_id": label[c],
                    "cosine": cosine,
                    "reason": (DropReason.EXACT if exact else DropReason.NEAR).value,
                }
            )

    pool = records.loc[keep, list(PhotoRecord.COLUMNS)].copy()
    pool["cluster_id"] = label[keep]
    pool["cluster_size"] = sizes[label[keep]]
    pool = pool.sort_values("id", kind="stable")
    duplicates = pd.DataFrame(dropped, columns=list(DUPLICATE_COLUMNS))
    duplicates["cosine"] = duplicates["cosine"].astype(np.float64).round(4)
    duplicates = duplicates.sort_values(["cluster_id", "dropped_id"], kind="stable")
    return DedupResult(
        pool.reset_index(drop=True), duplicates.reset_index(drop=True), cluster_sizes, conflicts
    )


# --- outputs ------------------------------------------------------------------------


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` to ``path`` via a temp file + rename (never half-written)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            frame.to_csv(fh, index=False, lineterminator="\n")
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json_atomic(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def decade_source_counts(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Photos per (source, decade) before and after de-duplication."""
    b = before.groupby(["source", "decade"]).size().rename("before")
    a = after.groupby(["source", "decade"]).size().rename("after")
    table = pd.concat([b, a], axis=1).fillna(0).astype(np.int64).sort_index().reset_index()
    return table.loc[:, ["source", "decade", "before", "after"]]


def format_counts_table(counts: pd.DataFrame) -> str:
    """Decade rows x source columns (plus totals), each cell ``before -> after``."""
    if counts.empty:
        return "(no photos)"
    wide = {
        col: counts.pivot_table(
            index="decade",
            columns="source",
            values=col,
            aggfunc="sum",
            fill_value=0,
            margins=True,
            margins_name="total",
        )
        for col in ("before", "after")
    }
    table = wide["before"].astype(str) + " -> " + wide["after"].astype(str)
    table.index = [f"{d}s" if d != "total" else d for d in table.index]
    return table.to_string()


def build_summary(
    load: LoadReport,
    missing_images: Counter[str],
    unreadable_images: int,
    counts: pd.DataFrame,
    result: DedupResult,
    *,
    threshold: float,
    max_label_disagreement: int,
) -> dict[str, Any]:
    reasons = Counter(result.duplicates["reason"].tolist())
    return {
        "params": {
            "duplicate_threshold": threshold,
            "max_label_disagreement": max_label_disagreement,
        },
        "inputs": {"files": load.files, "rows_read": load.rows_read},
        "dropped_before_dedup": {
            "malformed": load.malformed,
            "duplicate_id": load.duplicate_id,
            "invalid_label": load.invalid_label,
            "missing_image": dict(sorted(missing_images.items())),
            "unreadable_image": unreadable_images,
        },
        "dedup": {
            "photos_in": int(counts["before"].sum()) if len(counts) else 0,
            "photos_kept": len(result.pool),
            "dropped_exact": reasons.get(DropReason.EXACT.value, 0),
            "dropped_near": reasons.get(DropReason.NEAR.value, 0),
            "dropped_label_conflict": reasons.get(DropReason.LABEL_CONFLICT.value, 0),
            "label_conflict_clusters": result.conflict_clusters,
            "clusters_by_size": {str(k): v for k, v in sorted(result.cluster_sizes.items())},
        },
        "per_source_decade": counts.to_dict(orient="records"),
    }
