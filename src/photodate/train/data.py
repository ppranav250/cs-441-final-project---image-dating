"""Training data: split tables, nested training subsets and a threaded image loader.

The loader yields ``uint8`` NHWC numpy batches; normalisation happens on the
GPU. JPEG decoding and resizing run in a thread pool: Pillow releases the GIL
for both, and threads avoid the cost of spawn-started worker processes on macOS
(see ``photodate.data.embeddings.default_num_workers``).

Augmentation randomness comes from a generator seeded by ``(seed, epoch,
index)``, so a batch's pixels do not depend on thread scheduling and a resumed
run sees exactly the images an uninterrupted run would have.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from photodate import paths

LABEL_COLUMNS = ["id", "source", "year", "decade", "split"]


def load_split(split: str, photos_csv: Path | None = None) -> pd.DataFrame:
    """Rows of ``metadata/photos.csv`` in ``split``, with an absolute ``path`` column."""
    path = photos_csv or paths.METADATA_DIR / "photos.csv"
    table = pd.read_csv(path, usecols=LABEL_COLUMNS, dtype={"id": str, "source": str})
    table = table[table["split"] == split].reset_index(drop=True)
    if table.empty:
        raise ValueError(f"no rows with split == {split!r} in {path}")
    table["path"] = [
        str(paths.image_path(s, i)) for s, i in zip(table.source, table.id, strict=True)
    ]
    return table


def stratified_subset(table: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """A decade-stratified share of ``table``; nested across fractions for one seed.

    Each decade's rows are shuffled once with ``seed``; a fraction keeps the first
    ``ceil(fraction * n)`` of them, so the 10% subset is inside the 25% subset,
    which is inside the 50% subset. ``fraction == 1`` returns every row.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for _, group in table.groupby("decade", sort=True):
        order = group.index.to_numpy()[rng.permutation(len(group))]
        keep.append(order[: math.ceil(fraction * len(group))])
    return table.loc[np.sort(np.concatenate(keep))].reset_index(drop=True)


def archive_folds(photos: pd.DataFrame, source: str, n_folds: int) -> pd.Series:
    """Fold (0 .. n_folds-1) of each of ``source``'s collections, indexed by collection.

    Collections go largest first to the fold whose per-decade photo counts stay
    most even (smallest sum of squares), so the folds hold similar eras and each
    model trained without one fold sees a similar amount of data.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    rows = photos[photos["source"] == source]
    counts = rows.pivot_table(
        index="collection", columns="decade", values="id", aggfunc="count", fill_value=0
    )
    if len(counts) < n_folds:
        raise ValueError(f"{source} has {len(counts)} collections, fewer than {n_folds} folds")
    sizes = counts.sum(axis=1)
    order = sorted(counts.index, key=lambda c: (-int(sizes[c]), str(c)))
    totals = np.zeros((n_folds, counts.shape[1]))
    folds: dict[str, int] = {}
    for collection in order:
        row = counts.loc[collection].to_numpy(dtype=float)
        fold = int(np.argmin([((totals[f] + row) ** 2).sum() for f in range(n_folds)]))
        totals[fold] += row
        folds[collection] = fold
    return pd.Series(folds, name="fold").rename_axis("collection").sort_index()


def without_fold(
    table: pd.DataFrame, photos: pd.DataFrame, source: str, n_folds: int, fold: int
) -> pd.DataFrame:
    """``table`` minus the photos of ``source``'s collections in ``fold``."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")
    folds = archive_folds(photos, source, n_folds)
    held = photos[(photos["source"] == source) & photos["collection"].map(folds).eq(fold)]
    drop = pd.MultiIndex.from_frame(held[["source", "id"]])
    keep = ~pd.MultiIndex.from_frame(table[["source", "id"]]).isin(drop)
    return table[keep].reset_index(drop=True)


def load_photos(photos_csv: Path | None = None) -> pd.DataFrame:
    """The columns of ``metadata/photos.csv`` that archive folds need."""
    path = photos_csv or paths.METADATA_DIR / "photos.csv"
    return pd.read_csv(
        path,
        usecols=["id", "source", "collection", "decade", "split"],
        dtype={"id": str, "source": str, "collection": str},
    )


# --- transforms -------------------------------------------------------------------


@dataclass(frozen=True)
class TrainTransform:
    """RandomResizedCrop + optional flip + optional grayscale, all in one resize."""

    size: int
    scale_min: float
    hflip: bool
    grayscale_p: float
    ratio: tuple[float, float] = (3 / 4, 4 / 3)

    def crop_box(
        self, width: int, height: int, rng: np.random.Generator
    ) -> tuple[int, int, int, int]:
        """torchvision's RandomResizedCrop box, drawn from ``rng``."""
        area = width * height
        log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
        for _ in range(10):
            target = area * rng.uniform(self.scale_min, 1.0)
            aspect = math.exp(rng.uniform(*log_ratio))
            w = round(math.sqrt(target * aspect))
            h = round(math.sqrt(target / aspect))
            if 0 < w <= width and 0 < h <= height:
                x = int(rng.integers(0, width - w + 1))
                y = int(rng.integers(0, height - h + 1))
                return x, y, x + w, y + h
        side = min(width, height)  # fallback: central square
        x, y = (width - side) // 2, (height - side) // 2
        return x, y, x + side, y + side

    def __call__(self, path: str, rng: np.random.Generator) -> np.ndarray:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        box = self.crop_box(rgb.width, rgb.height, rng)
        out = rgb.resize((self.size, self.size), Image.Resampling.BILINEAR, box=box)
        if self.hflip and rng.random() < 0.5:
            out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.grayscale_p > 0 and rng.random() < self.grayscale_p:
            out = out.convert("L").convert("RGB")
        return np.asarray(out, dtype=np.uint8)


@dataclass(frozen=True)
class EvalTransform:
    """Resize the short side to ``size`` and centre-crop, optionally in grayscale."""

    size: int
    grayscale: bool = False

    def __call__(self, path: str, rng: np.random.Generator | None = None) -> np.ndarray:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        side = min(rgb.width, rgb.height)
        x, y = (rgb.width - side) // 2, (rgb.height - side) // 2
        box = (x, y, x + side, y + side)
        out = rgb.resize((self.size, self.size), Image.Resampling.BILINEAR, box=box)
        if self.grayscale:
            out = out.convert("L").convert("RGB")
        return np.asarray(out, dtype=np.uint8)


# --- loader -----------------------------------------------------------------------


@dataclass(frozen=True)
class Batch:
    images: np.ndarray  # (B, H, W, 3) uint8
    indices: np.ndarray  # positions in the loader's ``files``


class BatchLoader:
    """Ordered, prefetching batches decoded by a thread pool.

    ``shuffle`` permutes with ``(seed, epoch)`` and drops the last partial batch
    (training); otherwise order is preserved and every item is yielded once.
    """

    def __init__(
        self,
        files: Sequence[str],
        transform: TrainTransform | EvalTransform,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        threads: int,
        prefetch: int,
    ) -> None:
        if batch_size < 1 or threads < 1 or prefetch < 1:
            raise ValueError("batch_size, threads and prefetch must be >= 1")
        self.files = list(files)
        self.transform = transform
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.threads = threads
        self.prefetch = prefetch
        self.epoch = 0

    def __len__(self) -> int:
        n = len(self.files)
        return n // self.batch_size if self.shuffle else math.ceil(n / self.batch_size)

    def batches(self) -> list[np.ndarray]:
        n = len(self.files)
        if self.shuffle:
            order = np.random.default_rng([self.seed, self.epoch]).permutation(n)
        else:
            order = np.arange(n)
        return [order[i * self.batch_size : (i + 1) * self.batch_size] for i in range(len(self))]

    def _load(self, indices: np.ndarray) -> Batch:
        images = [
            self.transform(self.files[i], np.random.default_rng([self.seed, self.epoch, int(i)]))
            for i in indices
        ]
        return Batch(np.stack(images), indices)

    def __iter__(self) -> Iterator[Batch]:
        plan = self.batches()
        with ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="loader") as pool:
            pending: deque[Future[Batch]] = deque()
            nxt = 0
            try:
                while nxt < len(plan) or pending:
                    while nxt < len(plan) and len(pending) < self.prefetch:
                        pending.append(pool.submit(self._load, plan[nxt]))
                        nxt += 1
                    yield pending.popleft().result()
            finally:
                for future in pending:
                    future.cancel()
