"""Tests for the train/val/test split and the leakage check.

The leakage check runs FAISS, which must not share a process with torch (already
loaded in pytest's process), so those tests run in a fresh interpreter; see
``tests/test_dedup.py``.
"""

from __future__ import annotations

import json
import math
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

QUOTA_KW: dict[str, Any] = {"test_cap": 100, "test_max_fraction": 0.25, "val_fraction": 0.10}
SPLIT_KW: dict[str, Any] = {**QUOTA_KW, "max_eval_group_size": 5}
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
    assert split.split_sizes(n, **QUOTA_KW) == expected
    assert sum(expected) == n


def singletons(pool: pd.DataFrame) -> np.ndarray:
    return np.arange(len(pool))


def test_assign_splits_meets_quotas_exactly_with_singletons() -> None:
    pool = make_pool()
    photos = split.apply_split(pool, singletons(pool), seed=441, **SPLIT_KW)
    assert len(photos) == len(pool) and photos["id"].is_monotonic_increasing
    assert list(photos.columns) == [*pool.columns, *split.GROUP_COLUMNS]
    assert (photos["group_size"] == 1).all() and photos["group_id"].is_unique
    counts = pd.crosstab(photos["decade"], photos["split"])
    for decade, n in DECADE_SIZES.items():
        n_train, n_val, n_test = split.split_sizes(n, **QUOTA_KW)
        got = counts.loc[decade].reindex(list(split.SPLITS), fill_value=0)
        assert got.tolist() == [n_train, n_val, n_test], decade
    # Sparse decades keep at least 75% for training; big decades get the full test cap.
    assert counts.loc[1880, "test"] == 30 and counts.loc[1920, "test"] == 100


def test_lookalike_groups_chain_pairs() -> None:
    # 0-1 and 1-2 linked (0-2 not): one group; 3 alone; 4-5 another group.
    labels = split.lookalike_groups(6, np.array([0, 1, 4]), np.array([1, 2, 5]))
    assert labels.tolist() == [0, 0, 0, 1, 2, 2]
    assert split.lookalike_groups(3, np.array([], np.int64), np.array([], np.int64)).tolist() == [
        0,
        1,
        2,
    ]


def test_group_is_never_split_and_ids_are_canonical() -> None:
    pool = make_pool({1900: 40, 1910: 40})
    groups = singletons(pool)
    pair, chain = [0, 7], [3, 50, 61]  # 50 and 61 are 1910s photos
    groups[pair] = 1000
    groups[chain] = 2000
    for seed in range(30):
        photos = split.apply_split(pool, groups, seed=seed, **SPLIT_KW)
        by_id = photos.set_index("id")
        for members in (pair, chain):
            rows = by_id.loc[pool["id"].iloc[members]]
            assert len(set(rows["split"])) == 1
            assert len(set(rows["group_id"])) == 1
            assert (rows["group_size"] == len(members)).all()
    # group_id is the rank of the group's smallest id.
    assert (
        photos["group_id"].tolist()
        == pd.factorize(photos.groupby("group_id")["id"].transform("min"), sort=True)[0].tolist()
    )


def test_group_larger_than_max_eval_group_size_goes_to_train() -> None:
    pool = make_pool({1900: 400})
    groups = singletons(pool)
    big = np.arange(0, 400, 10)[:6]  # 6 > max_eval_group_size (5)
    small = np.arange(5, 400, 10)[:5]  # exactly 5: eligible for val/test
    groups[big] = -1
    groups[small] = -2
    small_splits = set()
    for seed in range(40):
        photos = split.apply_split(pool, groups, seed=seed, **SPLIT_KW).set_index("id")
        assert (photos.loc[pool["id"].iloc[big], "split"] == "train").all()
        small_splits.add(photos.loc[pool["id"].iloc[small[0]], "split"])
        counts = photos["split"].value_counts()
        assert (counts["val"], counts["test"]) == (30, 100)  # singletons fill the quotas
    assert small_splits > {"train"}  # the size-5 group does reach val/test for some seeds
    stats = split.group_stats(photos.reset_index(), max_eval_group_size=5)
    assert (stats.multi_groups, stats.multi_photos, stats.largest) == (2, 11, [6, 5])
    assert (stats.forced_train_groups, stats.forced_train_photos) == (1, 6)
    assert "forced to train" in stats.describe()


def test_multi_decade_group_respects_every_decade_quota() -> None:
    # 1900s: 8 photos -> test 2, val 1. 1910s: 4 photos -> test 1, val 0.
    pool = make_pool({1900: 8, 1910: 4})
    assert split.split_sizes(8, **QUOTA_KW)[1:] == (1, 2)
    assert split.split_sizes(4, **QUOTA_KW)[1:] == (0, 1)
    in_1900 = np.flatnonzero(pool["decade"] == 1900)
    in_1910 = np.flatnonzero(pool["decade"] == 1910)
    wide = [*in_1900[:2], *in_1910[:2]]  # needs 2 test slots in the 1910s: never fits
    pair = [in_1900[2], in_1910[2]]  # fits test or val only while both decades have room
    groups = singletons(pool)
    groups[wide] = -1
    groups[pair] = -2
    seen = set()
    for seed in range(60):
        photos = split.apply_split(pool, groups, seed=seed, **SPLIT_KW).set_index("id")
        assert (photos.loc[pool["id"].iloc[wide], "split"] == "train").all()
        pair_split = photos.loc[pool["id"].iloc[pair], "split"]
        assert len(set(pair_split)) == 1
        seen.add(pair_split.iloc[0])
        counts = pd.crosstab(photos["decade"], photos["split"]).reindex(
            columns=list(split.SPLITS), fill_value=0
        )
        assert counts.loc[1900, "test"] <= 2 and counts.loc[1900, "val"] <= 1
        assert counts.loc[1910, "test"] <= 1 and counts.loc[1910, "val"] == 0
        assert pair_split.iloc[0] != "val"  # 1910s val quota is 0
    assert seen == {"train", "test"}


def test_shortfall_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    # 1900s: 4 photos -> test quota 1, but the only eval-sized group has 2 photos.
    pool = make_pool({1900: 4})
    groups = np.array([0, 0, 1, 1])
    with caplog.at_level("WARNING", logger="photodate.data.split"):
        photos = split.apply_split(pool, groups, seed=0, **SPLIT_KW)
    assert (photos["split"] == "train").all()
    assert "1900s below quota: test 0/1 (short 1)" in caplog.text


def test_split_is_deterministic_and_independent_of_row_order() -> None:
    pool = make_pool()
    groups = singletons(pool)
    groups[[0, 5, 9]] = 0  # a few multi-photo groups (1860s + 1870s members)
    groups[[20, 21]] = 20
    a = split.apply_split(pool, groups, seed=441, **SPLIT_KW)
    pd.testing.assert_frame_equal(a, split.apply_split(pool, groups, seed=441, **SPLIT_KW))

    perm = np.random.default_rng(1).permutation(len(pool))
    relabel = np.random.default_rng(2).permutation(len(pool)) + 10_000  # arbitrary labels
    b = split.apply_split(pool.iloc[perm], relabel[groups][perm], seed=441, **SPLIT_KW)
    pd.testing.assert_frame_equal(a, b)

    c = split.apply_split(pool, groups, seed=442, **SPLIT_KW)
    assert not a["split"].equals(c["split"])


def test_split_is_random_not_by_source() -> None:
    pool = make_pool()
    photos = split.apply_split(pool, singletons(pool), seed=441, **SPLIT_KW)
    test_sources = photos.loc[photos["split"] == "test", "source"].value_counts()
    assert set(test_sources.index) == {"loc", "wikimedia"}


def test_summary_and_targets() -> None:
    pool = make_pool()
    photos = split.apply_split(pool, singletons(pool), seed=441, **SPLIT_KW)
    summary = split.split_summary(photos)
    assert list(summary.columns) == ["decade", "source", "train", "val", "test", "total"]
    assert summary["total"].sum() == len(photos)
    assert (summary[list(split.SPLITS)].sum(axis=1) == summary["total"]).all()
    assert split.decades_below_target(summary, 75) == {1860: 0, 1870: 2, 1880: 30, 1890: 74}
    table = split.format_split_table(summary)
    assert "1920s" in table and "total" in table


def test_rejects_bad_inputs() -> None:
    pool = make_pool({1900: 5})
    doubled = pd.concat([pool, pool.iloc[:1]])
    with pytest.raises(ValueError, match="unique"):
        split.assign_splits(doubled, singletons(doubled), seed=1, **SPLIT_KW)
    with pytest.raises(ValueError, match="groups has shape"):
        split.assign_splits(pool, np.arange(4), seed=1, **SPLIT_KW)


def test_empty_pool() -> None:
    pool = pd.DataFrame(columns=["id", "source", "decade", "sha256"])
    photos = split.apply_split(pool, np.array([], np.int64), seed=1, **SPLIT_KW)
    assert photos.empty and list(photos.columns) == [*pool.columns, *split.GROUP_COLUMNS]


# --- FAISS-backed checks (run torch-free) ---------------------------------------------

GROUP_THRESHOLD = load_data_config().dedup.group_threshold
DUPLICATE_THRESHOLD = load_data_config().dedup.duplicate_threshold


def rotated(base: np.ndarray, towards: np.ndarray, cosine: float) -> np.ndarray:
    """Unit vector at exactly ``cosine`` to unit ``base``, in the plane of ``towards``."""
    return cosine * base + math.sqrt(1 - cosine * cosine) * towards


def test_chained_lookalikes_form_one_group(tmp_path: Path) -> None:
    e = np.eye(6)
    angle = math.acos(0.96)
    vectors = np.stack(
        [
            e[0],
            math.cos(angle) * e[0] + math.sin(angle) * e[1],  # 0.96 to row 0
            math.cos(2 * angle) * e[0] + math.sin(2 * angle) * e[1],  # 0.96 to row 1 only
            e[2],
            rotated(e[2], e[3], 0.99),  # duplicate-level pair: also one group
            e[4],
        ]
    )
    assert float(vectors[0] @ vectors[2]) < GROUP_THRESHOLD
    np.save(tmp_path / "v.npy", vectors.astype(np.float32))
    labels = run_torch_free(
        f"""
        import numpy as np
        from photodate.data.dedup import find_near_duplicate_pairs
        from photodate.data.split import lookalike_groups
        v = np.load({str(tmp_path / "v.npy")!r})
        i, j, _ = find_near_duplicate_pairs(v, {GROUP_THRESHOLD!r})
        print(json.dumps(lookalike_groups(len(v), i, j).tolist()))
        """
    )
    assert labels == [0, 0, 0, 1, 1, 2]


def leakage_case(tmp_path: Path, photos: pd.DataFrame, vectors: np.ndarray) -> dict[str, Any]:
    photos.to_csv(tmp_path / "photos.csv", index=False)
    np.save(tmp_path / "v.npy", vectors.astype(np.float32))
    result: dict[str, Any] = run_torch_free(
        f"""
        import numpy as np, pandas as pd
        from photodate.data.split import LeakageError, assert_no_leakage, check_leakage
        photos = pd.read_csv({str(tmp_path / "photos.csv")!r}, dtype=str)
        vectors = np.load({str(tmp_path / "v.npy")!r})
        report = check_leakage(photos, vectors, {GROUP_THRESHOLD!r})
        try:
            assert_no_leakage(photos, vectors, {GROUP_THRESHOLD!r})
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


def test_leakage_check_detects_cross_split_lookalike(tmp_path: Path) -> None:
    # Cosine between the two thresholds: not a duplicate, but still leakage.
    cosine = (GROUP_THRESHOLD + DUPLICATE_THRESHOLD) / 2
    photos, vectors = orthogonal_photos(6)  # p1 val, p5 test
    vectors[5] = rotated(vectors[1], vectors[5], cosine)
    result = leakage_case(tmp_path, photos, vectors)
    assert result == {"raised": True, "near": [["p1", "p5"]], "sha": [], "dup_ids": []}


# --- scripts/04_split.py end to end (subprocess: FAISS must run torch-free) ---------------

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def write_pool_and_cache(
    metadata: Path, emb_dir: Path, vectors: np.ndarray, sha256: list[str] | None = None
) -> pd.DataFrame:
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
        sha256=sha256 or [f"{k:064x}" for k in range(n)],
    )
    pool = pd.DataFrame(rows).assign(cluster_id=range(n), cluster_size=1)
    write_csv_atomic(pool, metadata / "pool.csv")
    cfg = load_data_config().dedup
    EmbeddingCache.empty().merge(pool["id"], pool["sha256"], vectors.astype(np.float32)).save(
        cache_path(cfg.clip_model, cfg.clip_pretrained, emb_dir)
    )
    return pool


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


def test_split_script_keeps_lookalikes_together(tmp_path: Path) -> None:
    vectors = np.eye(400, 512)
    cosine = (GROUP_THRESHOLD + DUPLICATE_THRESHOLD) / 2
    for a, b in ((0, 1), (10, 20), (30, 31)):  # look-alikes, some across decades
        vectors[b] = rotated(vectors[a], vectors[b], cosine)
    vectors[50:60] = rotated(vectors[50], vectors[60], cosine)  # 10 copies: forced to train
    write_pool_and_cache(tmp_path, tmp_path / "emb", vectors)
    proc = run_split_script(tmp_path)
    assert proc.returncode == 0, proc.stderr
    photos = pd.read_csv(tmp_path / "photos.csv")
    assert len(photos) == 400 and set(photos["split"]) == set(split.SPLITS)
    assert {"group_id", "group_size", "split"} <= set(photos.columns)
    assert photos.groupby("group_id")["split"].nunique().max() == 1
    assert sorted(photos.loc[photos["group_size"] > 1, "group_size"].unique()) == [2, 10]
    assert (photos.loc[photos["group_size"] == 10, "split"] == "train").all()
    assert "forced to train (size > max_eval_group_size): 10 photos in 1 groups" in proc.stdout
    summary = pd.read_csv(tmp_path / "dataset_summary.csv")
    assert summary["total"].sum() == 400


def test_split_script_fails_loudly_on_leakage(tmp_path: Path) -> None:
    # 40 distinct-looking photos with identical bytes: not grouped (cosine 0), so
    # they spread across splits and the sha256 check must stop the script.
    vectors = np.eye(400, 512)
    sha = [f"{k:064x}" for k in range(400)]
    sha[:40] = [sha[0]] * 40
    write_pool_and_cache(tmp_path, tmp_path / "emb", vectors, sha256=sha)
    proc = run_split_script(tmp_path)
    assert proc.returncode == 2
    assert "split leakage detected" in proc.stderr
    assert not (tmp_path / "photos.csv").exists()
