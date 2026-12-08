"""Hand-crafted pixel statistics per image, with a resumable on-disk cache.

The features describe only the pixels of the processed JPEG (tone, colour,
contrast, sharpness, shape); no metadata such as source resolution or
collection is used. Intensities are on a 0-1 scale unless stated otherwise.

The cache is a CSV with columns ``id`` + ``FEATURES``, keyed by photo id only:
re-encoding a JPEG without changing its pixels leaves the features valid.
Missing ids are computed in a small process pool and merged in with periodic
atomic writes, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from photodate.data.dedup import write_csv_atomic

log = logging.getLogger(__name__)

FEATURES: tuple[str, ...] = (
    "colourfulness",  # Hasler & Süsstrunk (2003) M3, on a 0-255 scale; 0 for gray images
    "saturation_mean",  # HSV saturation
    "saturation_std",
    "brightness_mean",  # luma (ITU-R 601, PIL "L")
    "brightness_std",  # = RMS contrast of the luma
    "dynamic_range",  # luma 99th minus 1st percentile
    "sharpness",  # variance of the 4-neighbour Laplacian of the luma (0-255 scale)
    "entropy",  # Shannon entropy of the 256-bin luma histogram, bits
    "warmth",  # mean(R - B): > 0 for sepia / warm-toned prints
    "aspect_ratio",  # width / height
)

# Hasler & Süsstrunk (2003), "Measuring colourfulness in natural images", eq. M3.
_COLOURFULNESS_MEAN_WEIGHT = 0.3
_RANGE_PERCENTILES = (1.0, 99.0)
_LEVELS = 255.0


def image_stats(img: Image.Image) -> dict[str, float]:
    """All ``FEATURES`` for one image (any PIL mode; converted to RGB).

    >>> s = image_stats(Image.new("RGB", (40, 20), (128, 128, 128)))
    >>> s["colourfulness"], s["entropy"], s["sharpness"], s["aspect_ratio"]
    (0.0, 0.0, 0.0, 2.0)
    """
    rgb_img = img.convert("RGB")
    width, height = rgb_img.size
    if width == 0 or height == 0:
        raise ValueError("cannot compute statistics of an empty image")
    rgb = np.asarray(rgb_img, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    rg = r - g
    yb = 0.5 * (r + g) - b
    colourfulness = math.hypot(float(rg.std()), float(yb.std())) + (
        _COLOURFULNESS_MEAN_WEIGHT * math.hypot(float(rg.mean()), float(yb.mean()))
    )

    saturation = np.asarray(rgb_img.convert("HSV"), dtype=np.float64)[..., 1] / _LEVELS
    luma_u8 = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
    luma = luma_u8.astype(np.float64)
    low, high = np.percentile(luma, _RANGE_PERCENTILES)

    return {
        "colourfulness": colourfulness,
        "saturation_mean": float(saturation.mean()),
        "saturation_std": float(saturation.std()),
        "brightness_mean": float(luma.mean()) / _LEVELS,
        "brightness_std": float(luma.std()) / _LEVELS,
        "dynamic_range": float(high - low) / _LEVELS,
        "sharpness": laplacian_variance(luma),
        "entropy": histogram_entropy(luma_u8),
        "warmth": float((r - b).mean()) / _LEVELS,
        "aspect_ratio": width / height,
    }


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian over interior pixels (0 if too small).

    >>> laplacian_variance(np.full((5, 5), 7.0))
    0.0
    """
    g = np.asarray(gray, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {g.shape}")
    if min(g.shape) < 3:
        return 0.0
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def histogram_entropy(gray_u8: np.ndarray) -> float:
    """Shannon entropy (bits) of the 256-bin histogram of a uint8 image.

    >>> histogram_entropy(np.array([[0, 255], [255, 0]], dtype=np.uint8))
    1.0
    """
    counts = np.bincount(np.asarray(gray_u8, dtype=np.uint8).ravel(), minlength=256)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum()) + 0.0  # + 0.0 turns -0.0 into 0.0


def stats_for_file(path: str) -> dict[str, float]:
    """``image_stats`` of the image at ``path`` (str so it pickles cheaply)."""
    with Image.open(path) as img:
        return image_stats(img)


def _read_cache(cache_file: Path) -> pd.DataFrame:
    """The cached rows indexed by id, or an empty frame (also for an outdated layout)."""
    empty = pd.DataFrame(columns=list(FEATURES), index=pd.Index([], name="id"), dtype=np.float64)
    if not cache_file.exists():
        return empty
    frame = pd.read_csv(cache_file, dtype={"id": str})
    if list(frame.columns) != ["id", *FEATURES]:
        log.warning(
            "%s has columns %s, expected %s; recomputing every image",
            cache_file.name,
            list(frame.columns),
            ["id", *FEATURES],
        )
        return empty
    frame = frame.drop_duplicates("id", keep="last").set_index("id")
    return frame.astype(np.float64)


def _write_cache(frame: pd.DataFrame, cache_file: Path) -> None:
    write_csv_atomic(frame.sort_index().reset_index(), cache_file)


def load_image_stats(
    ids: Sequence[str],
    files: Sequence[Path | str],
    *,
    cache_file: Path,
    workers: int,
    chunksize: int,
    checkpoint_every: int,
    progress: bool = True,
) -> pd.DataFrame:
    """``FEATURES`` for ``ids`` (rows in that order, index ``id``), computing any missing.

    ``files[i]`` is the image for ``ids[i]``. Ids already in ``cache_file`` are
    not recomputed. With ``workers > 1`` images are processed in a spawned
    process pool of that size. Unreadable images raise; a run interrupted
    before that point keeps its checkpointed rows.
    """
    if len(ids) != len(files):
        raise ValueError(f"{len(ids)} ids but {len(files)} files")
    if pd.Index(ids).has_duplicates:
        raise ValueError("ids are not unique")
    if workers < 1 or chunksize < 1 or checkpoint_every < 1:
        raise ValueError("workers, chunksize and checkpoint_every must be >= 1")

    cache = _read_cache(cache_file)
    missing = ~pd.Index(ids).isin(cache.index)
    todo_ids = [i for i, m in zip(ids, missing, strict=True) if m]
    todo_files = [str(f) for f, m in zip(files, missing, strict=True) if m]
    log.info(
        "image stats: %d requested, %d cached, %d to compute",
        len(ids),
        len(ids) - len(todo_ids),
        len(todo_ids),
    )

    if todo_ids:
        cache = _compute_into(
            cache,
            todo_ids,
            todo_files,
            cache_file=cache_file,
            workers=workers,
            chunksize=chunksize,
            checkpoint_every=checkpoint_every,
            progress=progress,
        )
    return cache.loc[list(ids), list(FEATURES)]


def _compute_into(
    cache: pd.DataFrame,
    ids: list[str],
    files: list[str],
    *,
    cache_file: Path,
    workers: int,
    chunksize: int,
    checkpoint_every: int,
    progress: bool,
) -> pd.DataFrame:
    pending: list[dict[str, float]] = []
    pending_ids: list[str] = []

    def flush() -> None:
        nonlocal cache
        if pending:
            new = pd.DataFrame(pending, index=pd.Index(pending_ids, name="id"))[list(FEATURES)]
            cache = new if cache.empty else pd.concat([cache, new])
            _write_cache(cache, cache_file)
            pending.clear()
            pending_ids.clear()

    pool: ProcessPoolExecutor | None = None
    try:
        if workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            )
            results = pool.map(stats_for_file, files, chunksize=chunksize)
        else:
            results = map(stats_for_file, files)
        for photo_id, row in tqdm(
            zip(ids, results, strict=True),
            total=len(ids),
            unit="img",
            desc="image stats",
            disable=not progress,
        ):
            pending.append(row)
            pending_ids.append(photo_id)
            if len(pending) >= checkpoint_every:
                flush()
    finally:
        # Keep what was computed even when a later image fails.
        flush()
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    return cache
