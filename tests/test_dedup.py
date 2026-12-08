"""Tests for de-duplication and the embedding cache.

FAISS and torch each bundle an OpenMP runtime and must never be initialised in
the same process. pytest's process always has torch loaded (``--doctest-modules``
imports ``photodate.device``), so every test that executes FAISS runs it in a
fresh interpreter via ``run_torch_free``; everything else runs in-process on
hand-made arrays.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import photodate
from photodate import paths
from photodate.config import LabelConfig, load_data_config
from photodate.data import dedup
from photodate.data.embeddings import EmbeddingCache, EmbedItem, load_embeddings, update_cache
from photodate.data.schema import PhotoRecord

LABELS = LabelConfig(min_year=1860, max_year=1999, max_range_span=5)


# Subprocesses import the same photodate as this process, however it is installed.
SUBPROCESS_ENV = {**os.environ, "PYTHONPATH": str(Path(photodate.__file__).parents[1])}


def run_torch_free(code: str) -> Any:
    """Run ``code`` in a new interpreter that must not load torch; return its last JSON line."""
    script = (
        "import json, sys\n"
        + textwrap.dedent(code)
        + "\nassert 'torch' not in sys.modules, 'torch was imported in the FAISS process'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=SUBPROCESS_ENV,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def record(photo_id: str, **overrides: Any) -> dict[str, Any]:
    year_min = overrides.pop("year_min", 1920)
    year_max = overrides.pop("year_max", year_min)
    mid = (year_min + year_max) / 2
    base = PhotoRecord(
        id=photo_id,
        source=photo_id.split("_", maxsplit=1)[0],
        collection="c",
        title=f"title {photo_id}",
        date_string=f"{year_min}-{year_max}",
        year_min=year_min,
        year_max=year_max,
        year=mid,
        decade=int(mid) - int(mid) % 10,
        page_url="https://example.org/item",
        image_url="https://example.org/img.jpg",
        rights="public domain",
        width=384,
        height=256,
        source_width=1200,
        source_height=800,
        sha256=hashlib.sha256(photo_id.encode()).hexdigest(),
        downloaded_at="2026-12-01T00:00:00+00:00",
    )
    return {**asdict(base), **overrides}


def frame(*rows: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(PhotoRecord.COLUMNS))


def unit(*vectors: list[float]) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float64)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def no_pairs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.array([], np.int64), np.array([], np.int64), np.array([], np.float32)


# --- import hygiene / FAISS isolation ------------------------------------------------


def test_faiss_modules_do_not_import_torch() -> None:
    result = run_torch_free(
        """
        import photodate.data.dedup, photodate.data.split, photodate.data.embeddings
        import photodate.data.preview
        print(json.dumps({m: m in sys.modules for m in ("torch", "faiss", "open_clip")}))
        """
    )
    assert result == {"torch": False, "faiss": False, "open_clip": False}


def test_faiss_guard_refuses_when_torch_is_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", sys.modules.get("torch", types.ModuleType("torch")))
    with pytest.raises(RuntimeError, match="OpenMP"):
        dedup.find_near_duplicate_pairs(unit([1, 0], [0, 1]), 0.9)


def test_range_search_is_strictly_above_threshold(tmp_path: Path) -> None:
    c = np.float32(0.95)
    vectors = np.array(
        [[1, 0, 0], [c, np.sqrt(1 - c * c), 0], [0, 0, 1], [0, 0.1, 0.995], [1, 0, 0]],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(tmp_path / "v.npy", vectors)
    at_threshold = float(vectors[0] @ vectors[1])
    result = run_torch_free(
        f"""
        import numpy as np
        from photodate.data.dedup import find_near_duplicate_pairs
        v = np.load({str(tmp_path / "v.npy")!r})
        out = {{}}
        for name, t in (("at", {at_threshold!r}), ("below", {at_threshold - 1e-3!r})):
            i, j, s = find_near_duplicate_pairs(v, t, query_batch=2)
            out[name] = [[int(a), int(b), round(float(x), 3)] for a, b, x in zip(i, j, s)]
        print(json.dumps(out))
        """
    )
    # Pair (0, 1) has cosine exactly at the threshold: excluded, included just below it.
    assert result["at"] == [[0, 4, 1.0], [2, 3, 0.995]]
    assert result["below"] == [[0, 1, 0.95], [0, 4, 1.0], [1, 4, 0.95], [2, 3, 0.995]]


def test_only_pairs_above_duplicate_threshold_are_removed(tmp_path: Path) -> None:
    dedup_cfg = load_data_config().dedup
    dup_t, group_t = dedup_cfg.duplicate_threshold, dedup_cfg.group_threshold
    e = np.eye(7)

    def at(base: int, towards: int, cosine: float) -> np.ndarray:
        return cosine * e[base] + np.sqrt(1 - cosine * cosine) * e[towards]

    vectors = np.stack(
        [
            e[0],
            at(0, 1, (1 + dup_t) / 2),  # above duplicate_threshold: same photograph
            e[2],
            at(2, 3, (group_t + dup_t) / 2),  # look-alike only: both kept
            e[4],
            at(4, 5, dup_t - 1e-4),  # just below duplicate_threshold: both kept
            e[6],
        ]
    ).astype(np.float32)
    np.save(tmp_path / "v.npy", vectors)
    found = run_torch_free(
        f"""
        import numpy as np
        from photodate.data.dedup import find_near_duplicate_pairs
        i, j, s = find_near_duplicate_pairs(np.load({str(tmp_path / "v.npy")!r}), {dup_t!r})
        print(json.dumps([i.tolist(), j.tolist(), s.tolist()]))
        """
    )
    assert found[:2] == [[0], [1]]
    pairs = (np.array(found[0]), np.array(found[1]), np.array(found[2], np.float32))
    records = frame(*(record(f"loc_{k}", year_min=1920 + k % 2) for k in range(7)))
    result = dedup.resolve_clusters(records, vectors, pairs, max_label_disagreement=5)
    assert result.pool["id"].tolist() == [f"loc_{k}" for k in (0, 2, 3, 4, 5, 6)]
    assert result.duplicates[["dropped_id", "kept_id", "reason"]].to_numpy().tolist() == [
        ["loc_1", "loc_0", "near"]
    ]


# --- clustering ------------------------------------------------------------------------


def test_union_find_components_are_canonical() -> None:
    uf = dedup.UnionFind(6)
    uf.union(4, 1)
    uf.union(1, 5)
    uf.union(3, 2)
    assert uf.labels().tolist() == [0, 1, 2, 2, 1, 1]
    assert uf.find(5) == uf.find(4)


@pytest.mark.parametrize(
    ("mins", "maxs", "conflict"),
    [
        ([1920, 1925], [1920, 1925], False),  # 5 years apart: allowed
        ([1920, 1926], [1920, 1926], True),
        ([1910, 1918], [1915, 1918], False),  # 1910-15 and 1918: 3 years apart
        ([1900, 1903, 1906], [1900, 1903, 1906], True),  # pairwise fine, cluster spans 6
        ([1950], [1950], False),
    ],
)
def test_label_conflict(mins: list[int], maxs: list[int], conflict: bool) -> None:
    assert dedup.label_conflict(mins, maxs, 5) is conflict


def test_representative_prefers_narrow_label_then_resolution_then_id() -> None:
    rows = frame(
        record("loc_a", year_min=1920, year_max=1922, source_width=9000, source_height=9000),
        record("loc_b", year_min=1921, source_width=1000, source_height=1000),
        record("loc_c", year_min=1921, source_width=2000, source_height=1000),
        record("loc_d", year_min=1921, source_width=1000, source_height=2000),
    )
    assert rows.loc[dedup.select_representative(rows), "id"] == "loc_c"  # tie on area -> id
    assert rows.loc[dedup.select_representative(rows.iloc[:2]), "id"] == "loc_b"


def test_resolve_clusters_exact_near_conflict_and_singletons() -> None:
    same_sha = "e" * 64
    records = frame(
        record("loc_a", year_min=1920, source_width=800, source_height=600),
        record("loc_b", year_min=1921, source_width=3000, source_height=2000),
        record("loc_c", year_min=1919, year_max=1923),  # duplicate of b only; b is kept
        record("loc_d", year_min=1950, sha256=same_sha),
        record("wikimedia_d", year_min=1950, sha256=same_sha, source_width=4000),
        record("loc_f", year_min=1880),
        record("wikimedia_f", year_min=1890),  # contradicts loc_f
        record("loc_h", year_min=1960),
    )
    vectors = unit(
        [1, 0.0, 0, 0, 0],
        [1, 0.2, 0, 0, 0],
        [1, 0.4, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0.1],
        [0, 0, 0, 0, 1],
    )
    pairs = (np.array([0, 1, 5]), np.array([1, 2, 6]), np.array([0.98, 0.98, 0.99], np.float32))
    result = dedup.resolve_clusters(records, vectors, pairs, max_label_disagreement=5)

    assert result.pool["id"].tolist() == ["loc_b", "loc_h", "wikimedia_d"]
    assert result.pool.set_index("id")["cluster_size"].to_dict() == {
        "loc_b": 3,
        "loc_h": 1,
        "wikimedia_d": 2,
    }
    assert list(result.pool.columns) == list(dedup.POOL_COLUMNS)
    dup = result.duplicates.set_index("dropped_id")
    assert list(result.duplicates.columns) == list(dedup.DUPLICATE_COLUMNS)
    assert dup.loc["loc_a", ["kept_id", "reason"]].tolist() == ["loc_b", "near"]
    assert dup.loc["loc_c", ["kept_id", "reason"]].tolist() == ["loc_b", "near"]
    assert dup.loc["loc_d", ["kept_id", "reason"]].tolist() == ["wikimedia_d", "exact"]
    assert dup.loc["loc_d", "cosine"] == pytest.approx(1.0)
    assert dup.loc["loc_c", "cosine"] == pytest.approx(float(vectors[2] @ vectors[1]), abs=1e-4)
    assert set(dup.index[dup["reason"] == "label_conflict"]) == {"loc_f", "wikimedia_f"}
    assert (dup.loc[["loc_f", "wikimedia_f"], "kept_id"] == "").all()
    assert result.cluster_sizes == {3: 1, 2: 2}
    assert result.conflict_clusters == 1


def brute_force_pairs(
    vectors: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same contract as ``find_near_duplicate_pairs``, without FAISS."""
    sims = vectors @ vectors.T
    i, j = np.nonzero(np.triu(sims > threshold, k=1))
    return i.astype(np.int64), j.astype(np.int64), sims[i, j].astype(np.float32)


def chain_vectors(cosine: float, n: int = 3) -> np.ndarray:
    """``n`` unit vectors in a plane, consecutive ones at exactly ``cosine``."""
    angle = np.arccos(cosine) * np.arange(n)
    return np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)


def test_chain_ends_are_both_kept() -> None:
    # A~B and B~C are duplicates (cosine 0.99); A~C (cosine ~0.96) is not.
    vectors = chain_vectors(0.99)
    pairs = brute_force_pairs(vectors, 0.98)
    assert [(int(a), int(b)) for a, b in zip(pairs[0], pairs[1], strict=True)] == [(0, 1), (1, 2)]
    records = frame(record("loc_a"), record("loc_b"), record("loc_c"))  # equal priority -> id
    result = dedup.resolve_clusters(records, vectors, pairs, max_label_disagreement=5)
    assert result.pool["id"].tolist() == ["loc_a", "loc_c"]
    assert result.pool["cluster_size"].tolist() == [2, 1]
    assert result.pool["cluster_id"].tolist() == [0, 1]
    columns = ["dropped_id", "kept_id", "cluster_id", "reason"]
    assert result.duplicates[columns].to_numpy().tolist() == [["loc_b", "loc_a", 0, "near"]]
    assert result.cluster_sizes == {2: 1}

    # If the middle photo has the highest priority, it is kept and both ends are removed.
    records.loc[1, ["source_width", "source_height"]] = [4000, 3000]
    result = dedup.resolve_clusters(records, vectors, pairs, max_label_disagreement=5)
    assert result.pool["id"].tolist() == ["loc_b"]
    assert result.pool["cluster_size"].tolist() == [3]


@pytest.mark.parametrize("seed", range(5))
def test_greedy_dedup_invariants(seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Random walks: long chains of near-identical vectors plus random singletons.
    walks = [
        np.cumsum(rng.normal(scale=0.08, size=(12, 16)), axis=0) + rng.normal(size=16)
        for _ in range(6)
    ]
    raw = np.concatenate([*walks, rng.normal(size=(20, 16))])
    vectors = (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)
    n = len(vectors)
    shas = [hashlib.sha256(str(k).encode()).hexdigest() for k in range(n)]
    for a, b in ((3, 50), (90, 91)):  # byte-identical copies with unrelated vectors
        shas[b] = shas[a]
    records = frame(
        *(
            record(
                f"loc_{k:03d}",
                year_min=1900 + int(rng.integers(0, 3)),
                source_width=int(rng.integers(500, 3000)),
                sha256=shas[k],
            )
            for k in range(n)
        )
    )
    threshold = 0.98
    pairs = brute_force_pairs(vectors, threshold)
    assert len(pairs[0]) > 20  # the walks do produce chains
    result = dedup.resolve_clusters(records, vectors, pairs, max_label_disagreement=5)

    pos = {pid: k for k, pid in enumerate(records["id"])}

    def duplicates(a: str, b: str) -> bool:
        i, j = pos[a], pos[b]
        return shas[i] == shas[j] or float(vectors[i] @ vectors[j]) > threshold

    kept = result.pool["id"].tolist()
    assert result.conflict_clusters == 0 and len(kept) + len(result.duplicates) == n
    # Every removed photo duplicates the photo kept in its place.
    for dropped_id, kept_id in result.duplicates[["dropped_id", "kept_id"]].to_numpy():
        assert kept_id in kept and duplicates(dropped_id, kept_id)
    # No two kept photos duplicate each other.
    assert not any(duplicates(a, b) for k, a in enumerate(kept) for b in kept[k + 1 :])
    # cluster_size counts the kept photo plus its removed members.
    removed_per_kept = result.duplicates["kept_id"].value_counts()
    sizes = result.pool.set_index("id")["cluster_size"]
    assert (sizes - 1).to_dict() == removed_per_kept.reindex(sizes.index, fill_value=0).to_dict()
    # Deterministic and independent of row order.
    perm = rng.permutation(n)
    inverse = np.argsort(perm)
    shuffled_pairs = (inverse[pairs[0]], inverse[pairs[1]], pairs[2])
    again = dedup.resolve_clusters(
        records.iloc[perm], vectors[perm], shuffled_pairs, max_label_disagreement=5
    )
    pd.testing.assert_frame_equal(again.pool, result.pool)
    pd.testing.assert_frame_equal(again.duplicates, result.duplicates)


def test_label_conflict_drops_only_the_conflicting_star() -> None:
    # Chain A~B~C: A keeps B as its member; A and B disagree by 30 years, so the
    # star {A, B} is dropped. C is not a duplicate of A and is kept.
    vectors = chain_vectors(0.99)
    records = frame(record("loc_a", year_min=1900), record("loc_b", year_min=1930), record("loc_c"))
    result = dedup.resolve_clusters(
        records, vectors, brute_force_pairs(vectors, 0.98), max_label_disagreement=5
    )
    assert result.pool["id"].tolist() == ["loc_c"]
    dup = result.duplicates.set_index("dropped_id")
    assert dup["reason"].to_dict() == {"loc_a": "label_conflict", "loc_b": "label_conflict"}
    assert (dup["kept_id"] == "").all() and len(set(dup["cluster_id"])) == 1
    assert dup["cosine"].tolist() == pytest.approx([0.99, 0.99], abs=1e-4)
    assert result.conflict_clusters == 1


def test_resolve_clusters_rejects_repeated_ids() -> None:
    records = frame(record("loc_a"), record("loc_a", year_min=1950))
    with pytest.raises(ValueError, match="unique"):
        dedup.resolve_clusters(records, unit([1, 0], [0, 1]), no_pairs(), max_label_disagreement=5)


def test_exact_duplicates_with_contradictory_dates_are_dropped() -> None:
    sha = "a" * 64
    records = frame(
        record("loc_x", year_min=1900, sha256=sha), record("loc_y", year_min=1930, sha256=sha)
    )
    result = dedup.resolve_clusters(
        records, unit([1, 0], [1, 0]), no_pairs(), max_label_disagreement=5
    )
    assert result.pool.empty
    assert result.duplicates["reason"].tolist() == ["label_conflict", "label_conflict"]


def test_resolve_clusters_empty_input() -> None:
    result = dedup.resolve_clusters(
        frame(), np.empty((0, 0), np.float32), no_pairs(), max_label_disagreement=5
    )
    assert result.pool.empty and result.duplicates.empty
    assert list(result.pool.columns) == list(dedup.POOL_COLUMNS)


# --- loading -----------------------------------------------------------------------------


def write_source_csv(path: Path, rows: list[dict[str, Any]], partial_tail: str = "") -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=PhotoRecord.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        fh.write(partial_tail)


def test_load_source_records_validates_and_merges(tmp_path: Path) -> None:
    write_source_csv(
        tmp_path / "loc.csv",
        [record("loc_1"), record("loc_2", year_min=1931), record("loc_bad", year=1925.0)],
        partial_tail="loc_3,loc,coll,half-written row",  # downloader mid-write
    )
    write_source_csv(
        tmp_path / "wikimedia.csv", [record("wikimedia_1"), record("loc_1", source="wikimedia")]
    )
    (tmp_path / "empty.csv").touch()
    records, report = dedup.load_source_records(tmp_path, LABELS)

    assert records["id"].tolist() == ["loc_1", "loc_2", "wikimedia_1"]
    assert report.files == ["loc.csv", "wikimedia.csv"]
    assert (report.rows_read, report.malformed) == (6, 1)
    assert (report.duplicate_id, report.invalid_label) == (1, 1)
    assert records["year_min"].dtype == np.int64
    assert records.loc[records["id"] == "loc_2", "decade"].item() == 1930


def test_load_source_records_rejects_wrong_schema(tmp_path: Path) -> None:
    (tmp_path / "x.csv").write_text("id,source\nx_1,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks PhotoRecord columns"):
        dedup.load_source_records(tmp_path, LABELS)


def test_load_source_records_no_files(tmp_path: Path) -> None:
    records, report = dedup.load_source_records(tmp_path, LABELS)
    assert records.empty and report.rows_read == 0


def test_drop_missing_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "IMAGES_DIR", tmp_path)
    (tmp_path / "loc").mkdir()
    (tmp_path / "loc" / "loc_1.jpg").write_bytes(b"x")
    records = frame(record("loc_1"), record("loc_2"), record("wikimedia_3"))
    kept, missing = dedup.drop_missing_images(records)
    assert kept["id"].tolist() == ["loc_1"]
    assert missing == {"loc": 1, "wikimedia": 1}


def test_outputs_roundtrip(tmp_path: Path) -> None:
    records = frame(record("loc_1"), record("loc_2", year_min=1950))
    result = dedup.resolve_clusters(
        records, unit([1, 0], [0, 1]), no_pairs(), max_label_disagreement=5
    )
    dedup.write_csv_atomic(result.pool, tmp_path / "pool.csv")
    back = dedup.read_records_csv(tmp_path / "pool.csv")
    pd.testing.assert_frame_equal(back, result.pool, check_dtype=False)
    assert back["cluster_size"].dtype == np.int64
    counts = dedup.decade_source_counts(records, result.pool)
    assert counts.to_dict(orient="records") == [
        {"source": "loc", "decade": 1920, "before": 1, "after": 1},
        {"source": "loc", "decade": 1950, "before": 1, "after": 1},
    ]
    assert "1950s" in dedup.format_counts_table(counts)
    assert list(tmp_path.iterdir()) == [tmp_path / "pool.csv"]  # no temp files left


# --- embedding cache (numpy only) ----------------------------------------------------------


def test_cache_merge_save_load_and_staleness(tmp_path: Path) -> None:
    path = tmp_path / "emb.npz"
    cache = EmbeddingCache.empty().merge(["a", "b"], ["s1", "s2"], unit([1, 0], [0, 1]))
    cache.save(path)
    loaded = EmbeddingCache.load(path)
    assert loaded.ids.tolist() == ["a", "b"] and loaded.dim == 2
    assert loaded.stale_mask(["a", "b", "c"], ["s1", "CHANGED", "s3"]).tolist() == [
        False,
        True,
        True,
    ]
    updated = loaded.merge(["b", "c"], ["s2new", "s3"], unit([1, 1], [-1, 0]))
    assert sorted(updated.ids.tolist()) == ["a", "b", "c"]
    np.testing.assert_allclose(updated.lookup(["c", "b"]), unit([-1, 0], [1, 1]))
    with pytest.raises(KeyError, match="no cached embedding"):
        updated.lookup(["zzz"])
    with pytest.raises(KeyError, match="different image"):
        updated.lookup(["b"], sha256=["s2"])
    updated.save(path)
    np.testing.assert_allclose(load_embeddings(["a"], sha256=["s1"], path=path), unit([1, 0]))


def test_cache_rejects_dimension_mismatch() -> None:
    cache = EmbeddingCache.empty().merge(["a"], ["s"], unit([1, 0]))
    with pytest.raises(ValueError, match="dimension"):
        cache.merge(["b"], ["t"], unit([1, 0, 0]))


def test_update_cache_skips_cached_items_without_loading_a_model(tmp_path: Path) -> None:
    path = tmp_path / "emb.npz"
    EmbeddingCache.empty().merge(["a"], ["s"], unit([1, 0])).save(path)
    report = update_cache(
        [EmbedItem("a", "s", "unused.jpg")],
        cache_file=path,
        model_name="no-such-model",
        pretrained="none",
        batch_size=4,
    )
    assert (report.requested, report.cached, report.embedded) == (1, 1, 0)


@pytest.mark.slow
@pytest.mark.mps
@pytest.mark.skipif(sys.platform != "darwin", reason="MPS only exists on macOS")
def test_clip_embeds_on_mps(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    items = []
    for k in range(512):
        path = tmp_path / f"{k}.jpg"
        arr = rng.integers(0, 256, size=(256, 320 + k % 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(path, quality=90)
        items.append(EmbedItem(f"id{k}", f"sha{k}", str(path)))
    (tmp_path / "broken.jpg").write_bytes(b"not a jpeg")
    items.append(EmbedItem("broken", "shaX", str(tmp_path / "broken.jpg")))

    cache_file = tmp_path / "emb.npz"
    kwargs: dict[str, Any] = {
        "cache_file": cache_file,
        "model_name": "ViT-B-32",
        "pretrained": "openai",
        "batch_size": 128,
        "progress": False,
    }
    report = update_cache(items, **kwargs)
    print(f"\nCLIP ViT-B/32 on MPS: {report.images_per_s:.0f} images/s")
    assert report.embedded == 512 and report.failed_ids == ["broken"]
    vectors = load_embeddings([it.id for it in items[:-1]], path=cache_file)
    assert vectors.shape == (512, 512) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert update_cache(items[:-1], **kwargs).embedded == 0  # incremental
