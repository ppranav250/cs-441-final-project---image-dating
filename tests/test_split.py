"""Tests for the train/val/test split and the leakage check.

The leakage check runs FAISS, which must not share a process with torch (already
loaded in pytest's process), so those tests run in a fresh interpreter; see
``tests/test_dedup.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import photodate
from photodate.config import load_data_config
from photodate.data import split
from photodate.data.dedup import write_csv_atomic
from photodate.data.embeddings import EmbeddingCache, cache_path
from photodate.data.schema import PhotoRecord

SPLIT_KW: dict[str, Any] = {"test_cap": 100, "test_max_fraction": 0.25, "val_fraction": 0.10}
DECADE_SIZES = {1860: 3, 1870: 10, 1880: 120, 1890: 299, 1900: 300, 1910: 400, 1920: 1500}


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


def make_pool(sizes: dict[int, int] = DECADE_SIZES) -> pd.DataFrame:
    rows = []
    for decade, n in sizes.items():
        for k in range(n):
            pid = f"{'loc' if k % 3 else 'wikimedia'}_{decade}_{k:04d}"
            rows.append(
                {
                    "id": pid,
                    "source": pid.split("_", maxsplit=1)[0],
                    "decade": decade,
                    "sha256": f"{decade:04d}{k:060d}",
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, (0, 0, 0)),
        (1, (1, 0, 0)),
        (3, (3, 0, 0)),
        (4, (3, 0, 1)),
        (10, (7, 1, 2)),
        (299, (202, 23, 74)),
        (300, (202, 23, 75)),
        (399, (270, 30, 99)),
        (400, (270, 30, 100)),
        (1500, (1260, 140, 100)),
    ],
)
def test_split_sizes(n: int, expected: tuple[int, int, int]) -> None:
    assert split.split_sizes(n, **SPLIT_KW) == expected
    assert sum(expected) == n


def test_assign_splits_sizes_per_decade() -> None:
    pool = make_pool()
    photos = split.apply_split(pool, seed=441, **SPLIT_KW)
    assert len(photos) == len(pool) and photos["id"].is_monotonic_increasing
    counts = pd.crosstab(photos["decade"], photos["split"])
    for decade, n in DECADE_SIZES.items():
        n_train, n_val, n_test = split.split_sizes(n, **SPLIT_KW)
        got = counts.loc[decade].reindex(list(split.SPLITS), fill_value=0)
        assert got.tolist() == [n_train, n_val, n_test], decade
    # Sparse decades keep at least 75% for training; big decades get the full test cap.
    assert counts.loc[1880, "test"] == 30 and counts.loc[1920, "test"] == 100


def test_split_is_deterministic_and_independent_of_row_order() -> None:
    pool = make_pool()
    a = split.apply_split(pool, seed=441, **SPLIT_KW)
    shuffled = pool.sample(frac=1.0, random_state=np.random.default_rng(1))
    b = split.apply_split(shuffled, seed=441, **SPLIT_KW)
    pd.testing.assert_frame_equal(a, b)
    c = split.apply_split(pool, seed=442, **SPLIT_KW)
    assert not a["split"].equals(c["split"])


def test_adding_photos_to_one_decade_leaves_others_unchanged() -> None:
    before = split.apply_split(make_pool(), seed=441, **SPLIT_KW).set_index("id")["split"]
    grown = make_pool({**DECADE_SIZES, 1920: 1600})
    after = split.apply_split(grown, seed=441, **SPLIT_KW).set_index("id")["split"]
    other = [i for i in before.index if "_1920_" not in i]
    assert after.loc[other].equals(before.loc[other])


def test_split_is_random_not_by_source() -> None:
    photos = split.apply_split(make_pool(), seed=441, **SPLIT_KW)
    test_sources = photos.loc[photos["split"] == "test", "source"].value_counts()
    assert set(test_sources.index) == {"loc", "wikimedia"}


def test_summary_and_targets() -> None:
    photos = split.apply_split(make_pool(), seed=441, **SPLIT_KW)
    summary = split.split_summary(photos)
    assert list(summary.columns) == ["decade", "source", "train", "val", "test", "total"]
    assert summary["total"].sum() == len(photos)
    assert (summary[list(split.SPLITS)].sum(axis=1) == summary["total"]).all()
    assert split.decades_below_target(summary, 75) == {1860: 0, 1870: 2, 1880: 30, 1890: 74}
    table = split.format_split_table(summary)
    assert "1920s" in table and "total" in table


def test_rejects_duplicate_ids() -> None:
    pool = make_pool({1900: 5})
    with pytest.raises(ValueError, match="unique"):
        split.assign_splits(pd.concat([pool, pool.iloc[:1]]), seed=1, **SPLIT_KW)


# --- leakage check (FAISS, run torch-free) ------------------------------------------------


def leakage_case(tmp_path: Path, photos: pd.DataFrame, vectors: np.ndarray) -> dict[str, Any]:
    photos.to_csv(tmp_path / "photos.csv", index=False)
    np.save(tmp_path / "v.npy", vectors.astype(np.float32))
    result: dict[str, Any] = run_torch_free(
        f"""
        import numpy as np, pandas as pd
        from photodate.data.split import LeakageError, assert_no_leakage, check_leakage
        photos = pd.read_csv({str(tmp_path / "photos.csv")!r}, dtype=str)
        vectors = np.load({str(tmp_path / "v.npy")!r})
        report = check_leakage(photos, vectors, 0.95)
        try:
            assert_no_leakage(photos, vectors, 0.95)
            raised = False
        except LeakageError:
            raised = True
        print(json.dumps({{
            "raised": raised,
            "near": report.near_pairs[["id_a", "id_b"]].values.tolist(),
            "sha": report.shared_sha256["splits"].tolist(),
            "dup_ids": report.duplicate_ids,
        }}))
        """
    )
    return result


def orthogonal_photos(n: int) -> tuple[pd.DataFrame, np.ndarray]:
    photos = pd.DataFrame(
        {
            "id": [f"p{k}" for k in range(n)],
            "sha256": [f"{k:064d}" for k in range(n)],
            "split": [split.SPLITS[k % 3] for k in range(n)],
        }
    )
    return photos, np.eye(n, dtype=np.float32)


def test_leakage_check_passes_clean_split(tmp_path: Path) -> None:
    photos, vectors = orthogonal_photos(6)
    result = leakage_case(tmp_path, photos, vectors)
    assert result == {"raised": False, "near": [], "sha": [], "dup_ids": []}


def test_leakage_check_detects_planted_duplicates(tmp_path: Path) -> None:
    photos, vectors = orthogonal_photos(6)  # p0 train, p1 val, p2 test, p3 train, ...
    vectors[2] = vectors[0] * 0.99 + vectors[2] * 0.01  # test p2 ~ train p0
    vectors[2] /= np.linalg.norm(vectors[2])
    photos.loc[4, "sha256"] = photos.loc[5, "sha256"]  # val p4 and test p5: same bytes
    vectors[4] = vectors[5]
    vectors[3] = vectors[0]  # p3 and p0 both train: allowed
    result = leakage_case(tmp_path, photos, vectors)
    assert result["raised"] is True
    assert result["near"] == [["p0", "p2"], ["p2", "p3"], ["p4", "p5"]]
    assert result["sha"] == ["test/val"]


# --- scripts/04_split.py end to end (subprocess: FAISS must run torch-free) ---------------

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def write_pool_and_cache(metadata: Path, emb_dir: Path, vectors: np.ndarray) -> None:
    n = len(vectors)
    rows: dict[str, list[Any]] = {col: ["x"] * n for col in PhotoRecord.COLUMNS}
    for col in ("width", "height", "source_width", "source_height"):
        rows[col] = [256] * n
    year = [1900 + k % 100 for k in range(n)]
    rows.update(
        id=[f"loc_{k:05d}" for k in range(n)],
        source=["loc"] * n,
        year_min=year,
        year_max=year,
        year=[float(y) for y in year],
        decade=[y - y % 10 for y in year],
        sha256=[f"{k:064x}" for k in range(n)],
    )
    pool = pd.DataFrame(rows).assign(cluster_id=range(n), cluster_size=1)
    write_csv_atomic(pool, metadata / "pool.csv")
    cfg = load_data_config().dedup
    EmbeddingCache.empty().merge(pool["id"], pool["sha256"], vectors).save(
        cache_path(cfg.clip_model, cfg.clip_pretrained, emb_dir)
    )


def run_split_script(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "04_split.py"),
            "--metadata-dir",
            str(tmp_path),
            "--embeddings-dir",
            str(tmp_path / "emb"),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=SUBPROCESS_ENV,
    )


def test_split_script_writes_outputs(tmp_path: Path) -> None:
    vectors = np.eye(400, 512, dtype=np.float32)
    write_pool_and_cache(tmp_path, tmp_path / "emb", vectors)
    proc = run_split_script(tmp_path)
    assert proc.returncode == 0, proc.stderr
    photos = pd.read_csv(tmp_path / "photos.csv")
    assert len(photos) == 400 and set(photos["split"]) == set(split.SPLITS)
    summary = pd.read_csv(tmp_path / "dataset_summary.csv")
    assert summary["total"].sum() == 400


def test_split_script_fails_loudly_on_leakage(tmp_path: Path) -> None:
    vectors = np.eye(400, 512, dtype=np.float32)
    vectors[:40] = vectors[0]  # 40 copies of one photo spread across decades and splits
    write_pool_and_cache(tmp_path, tmp_path / "emb", vectors)
    proc = run_split_script(tmp_path)
    assert proc.returncode == 2
    assert "split leakage detected" in proc.stderr
    assert not (tmp_path / "photos.csv").exists()
