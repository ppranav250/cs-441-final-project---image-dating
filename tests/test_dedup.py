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
from photodate.config import LabelConfig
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
        record("loc_c", year_min=1919, year_max=1923),  # chained to b only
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
