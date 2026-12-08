"""CLIP image embeddings with an incremental, content-checked on-disk cache.

The cache is one ``.npz`` per (model, pretrained tag) under
``paths.EMBEDDINGS_DIR`` holding three parallel arrays:

- ``ids``: photo ids (unicode),
- ``sha256``: digest of the image bytes each vector was computed from,
- ``vectors``: float32, L2-normalised, shape ``(n, dim)``.

Re-running only embeds ids that are new or whose image changed (different
sha256); cached rows for ids no longer requested are kept but ignored. Writes
are atomic (temp file + rename), so an interrupted run never corrupts the cache,
and long runs checkpoint periodically.

Process isolation
-----------------
The PyPI wheels of ``torch`` and ``faiss-cpu`` each bundle their own OpenMP
runtime. On macOS, initialising both in one process aborts the interpreter
(``OMP: Error #15``). This module therefore imports ``torch`` and ``open_clip``
only inside the functions that compute embeddings, so importing it for the
numpy-only cache API (``load_embeddings``) never loads torch.
``update_cache_isolated`` runs the computation in a fresh spawned process, so
the caller can use FAISS afterwards.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from photodate import paths
from photodate.config import load_data_config
from photodate.logs import setup_logging

if TYPE_CHECKING:
    import torch

log = logging.getLogger(__name__)

_CACHE_VERSION = 1


def default_num_workers() -> int:
    """DataLoader workers for JPEG decoding: 0 (in-process) on macOS.

    Measured on an M5 with spawn-started workers (2048 images, 256 px): the
    in-process loader decoded ~650 img/s, while 2 and 4 workers delivered only
    ~170 and ~90 img/s, and end-to-end CLIP throughput fell from ~200 to
    ~110/~70 img/s. In-process decoding outpaces the ViT-B/32 forward pass
    (~280 img/s), so workers cannot help there. Elsewhere (Linux, fork) use a
    few workers.
    """
    if sys.platform == "darwin":
        return 0
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def cache_path(model_name: str, pretrained: str, cache_dir: Path | None = None) -> Path:
    """Cache file for one (model, pretrained) pair.

    >>> cache_path("ViT-B-32", "openai", Path("emb")).as_posix()
    'emb/clip_ViT-B-32_openai.npz'
    """
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", f"clip_{model_name}_{pretrained}")
    return (cache_dir if cache_dir is not None else paths.EMBEDDINGS_DIR) / f"{tag}.npz"


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation in float64, returned as float32."""
    v = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if v.size and not np.all(norms > 0):
        raise ValueError("cannot normalise an all-zero embedding")
    return (v / np.where(norms > 0, norms, 1.0)).astype(np.float32)


@dataclass(frozen=True)
class EmbeddingCache:
    """Immutable view of the cache; ``merge`` returns a new instance."""

    ids: np.ndarray
    sha256: np.ndarray
    vectors: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.ids)
        if self.vectors.ndim != 2 or self.vectors.shape[0] != n or len(self.sha256) != n:
            raise ValueError(
                f"inconsistent cache arrays: ids={n}, sha256={len(self.sha256)}, "
                f"vectors={self.vectors.shape}"
            )
        if self.vectors.dtype != np.float32:
            raise ValueError(f"vectors must be float32, got {self.vectors.dtype}")
        if pd.Index(self.ids).has_duplicates:
            raise ValueError("cache ids are not unique")

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def empty(cls) -> EmbeddingCache:
        return cls(np.array([], dtype=str), np.array([], dtype=str), np.empty((0, 0), np.float32))

    @classmethod
    def load(cls, path: Path) -> EmbeddingCache:
        """Load the cache, or an empty one if ``path`` does not exist."""
        if not path.exists():
            return cls.empty()
        with np.load(path, allow_pickle=False) as data:
            version = int(data["version"]) if "version" in data else -1
            if version != _CACHE_VERSION:
                raise ValueError(f"{path}: cache version {version}, expected {_CACHE_VERSION}")
            return cls(data["ids"].astype(str), data["sha256"].astype(str), data["vectors"].copy())

    def save(self, path: Path) -> None:
        """Atomically write the cache (temp file in the same directory + rename)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(
                    fh,
                    version=np.array(_CACHE_VERSION),
                    ids=self.ids.astype(str),
                    sha256=self.sha256.astype(str),
                    vectors=self.vectors,
                )
            Path(tmp).replace(path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def positions(self, ids: Sequence[str]) -> np.ndarray:
        """Row index of each id in the cache, -1 where absent."""
        return pd.Index(self.ids).get_indexer(pd.Index(list(ids), dtype=object))

    def stale_mask(self, ids: Sequence[str], sha256: Sequence[str]) -> np.ndarray:
        """True where ``ids[i]`` is absent or was embedded from different bytes."""
        pos = self.positions(ids)
        mask = pos < 0
        present = ~mask
        mask[present] = self.sha256[pos[present]] != np.asarray(sha256, dtype=str)[present]
        return mask

    def merge(
        self, ids: Sequence[str], sha256: Sequence[str], vectors: np.ndarray
    ) -> EmbeddingCache:
        """Return a cache with these rows added; rows for existing ids are replaced."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(ids) == 0:
            return self
        if len(self) == 0:
            return EmbeddingCache(
                np.asarray(ids, dtype=str), np.asarray(sha256, dtype=str), vectors
            )
        if vectors.shape[1] != self.dim:
            raise ValueError(f"dimension mismatch: cache {self.dim}, new {vectors.shape[1]}")
        keep = ~pd.Index(self.ids).isin(list(ids))
        return EmbeddingCache(
            np.concatenate([self.ids[keep], np.asarray(ids, dtype=str)]),
            np.concatenate([self.sha256[keep], np.asarray(sha256, dtype=str)]),
            np.concatenate([self.vectors[keep], vectors]),
        )

    def lookup(self, ids: Sequence[str], sha256: Sequence[str] | None = None) -> np.ndarray:
        """Vectors for ``ids`` in order; ``KeyError`` if any is missing or stale."""
        pos = self.positions(ids)
        missing = [ids[i] for i in np.flatnonzero(pos < 0).tolist()]
        if missing:
            raise KeyError(
                f"{len(missing)} ids have no cached embedding (first: {missing[:5]}); "
                "run scripts/03_dedup.py to update the cache"
            )
        if sha256 is not None:
            stale = np.flatnonzero(self.sha256[pos] != np.asarray(sha256, dtype=str))
            if stale.size:
                first = [ids[i] for i in stale[:5].tolist()]
                raise KeyError(
                    f"{stale.size} cached embeddings were computed from different image "
                    f"bytes (first: {first}); re-run scripts/03_dedup.py"
                )
        return self.vectors[pos]


def load_embeddings(
    ids: Sequence[str],
    *,
    sha256: Sequence[str] | None = None,
    path: Path | None = None,
) -> np.ndarray:
    """L2-normalised float32 CLIP embeddings for ``ids``, shape ``(len(ids), dim)``.

    ``path`` defaults to the cache for the model in ``configs/data.yaml``
    (``dedup.clip_model`` / ``dedup.clip_pretrained``). Pass ``sha256`` to also
    verify each vector was computed from the current image bytes. numpy-only:
    safe to call in a process that uses FAISS.
    """
    if path is None:
        dedup_cfg = load_data_config().dedup
        path = cache_path(dedup_cfg.clip_model, dedup_cfg.clip_pretrained)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/03_dedup.py first")
    return EmbeddingCache.load(path).lookup(ids, sha256)


# --- computing embeddings (torch is imported lazily below this line) --------


@dataclass(frozen=True, slots=True)
class EmbedItem:
    """One image to embed."""

    id: str
    sha256: str
    path: str  # str, not Path, keeps pickling to spawned workers trivial


@dataclass
class EmbedReport:
    requested: int = 0
    cached: int = 0
    embedded: int = 0
    failed_ids: list[str] = field(default_factory=list)
    # Steady-state throughput: images after the first batch / time since the
    # first batch arrived (excludes model load, worker start-up and warm-up).
    images_per_s: float = math.nan


class _ImageFiles:
    """Map-style dataset over image files (duck-typed so torch is not needed at import).

    Undecodable files do not abort the run: they yield a blank image and
    ``ok=False`` so the caller can report and exclude them.
    """

    def __init__(self, files: Sequence[str], transform: Callable[[Image.Image], Any]) -> None:
        self.files = list(files)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[Any, bool]:
        try:
            with Image.open(self.files[index]) as img:
                return self.transform(img.convert("RGB")), True
        except (OSError, ValueError, SyntaxError):  # UnidentifiedImageError is an OSError
            return self.transform(Image.new("RGB", (256, 256))), False


def _assert_no_faiss() -> None:
    if "faiss" in sys.modules:
        raise RuntimeError(
            "torch must not be used in a process that has imported faiss (two OpenMP "
            "runtimes abort the interpreter on macOS); use update_cache_isolated()"
        )


def load_clip(
    model_name: str, pretrained: str, device: torch.device
) -> tuple[torch.nn.Module, Callable[[Image.Image], Any]]:
    """Create an open_clip model in eval mode plus its inference preprocess transform.

    OpenAI CLIP weights were trained with QuickGELU; open_clip's plain model
    names (e.g. ``ViT-B-32``) default to GELU, so the activation is forced from
    the pretrained tag's config to match the weights.
    """
    _assert_no_faiss()
    import open_clip  # noqa: PLC0415 - lazy: see module docstring

    tag_cfg = open_clip.get_pretrained_cfg(model_name, pretrained) or {}
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=device,
        force_quick_gelu=bool(tag_cfg.get("quick_gelu", False)),
    )
    model.eval()
    return model, preprocess


def iter_embeddings(
    files: Sequence[str],
    *,
    model_name: str,
    pretrained: str,
    batch_size: int,
    num_workers: int,
    device: torch.device | None = None,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield ``(start, vectors, ok)`` per batch, in input order.

    ``vectors`` are float32 and L2-normalised; rows where ``ok`` is False came
    from undecodable files and must be discarded.
    """
    _assert_no_faiss()
    # Lazy imports keep torch out of processes that only need the numpy cache API.
    import torch  # noqa: PLC0415
    from torch.utils.data import DataLoader  # noqa: PLC0415

    from photodate.device import get_device  # noqa: PLC0415 - imports torch

    device = device or get_device()
    model, preprocess = load_clip(model_name, pretrained, device)
    dataset = _ImageFiles(files, preprocess)
    loader: DataLoader[Any] = DataLoader(
        cast(Any, dataset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,  # not supported for MPS
        persistent_workers=False,
    )
    start = 0
    with torch.inference_mode():
        for pixels, ok in loader:
            features = model.encode_image(pixels.to(device), normalize=True)  # type: ignore[operator]
            vectors = l2_normalise(features.float().cpu().numpy())
            yield start, vectors, ok.numpy().astype(bool)
            start += len(vectors)


def update_cache(
    items: Sequence[EmbedItem],
    *,
    cache_file: Path,
    model_name: str,
    pretrained: str,
    batch_size: int,
    num_workers: int | None = None,
    checkpoint_every: int = 8192,
    device: torch.device | None = None,
    progress: bool = True,
) -> EmbedReport:
    """Embed every item that is absent or stale in ``cache_file``; checkpoint as it goes."""
    cache = EmbeddingCache.load(cache_file)
    report = EmbedReport(requested=len(items))
    stale = cache.stale_mask([it.id for it in items], [it.sha256 for it in items])
    todo = [it for it, s in zip(items, stale, strict=True) if s]
    report.cached = len(items) - len(todo)
    log.info(
        "embeddings: %d requested, %d cached, %d to compute",
        len(items),
        report.cached,
        len(todo),
    )
    if not todo:
        return report

    pending_ids: list[str] = []
    pending_sha: list[str] = []
    pending_vecs: list[np.ndarray] = []

    def flush() -> None:
        nonlocal cache
        if pending_ids:
            cache = cache.merge(pending_ids, pending_sha, np.concatenate(pending_vecs))
            cache.save(cache_file)
            pending_ids.clear()
            pending_sha.clear()
            pending_vecs.clear()

    batches = iter_embeddings(
        [it.path for it in todo],
        model_name=model_name,
        pretrained=pretrained,
        batch_size=batch_size,
        num_workers=default_num_workers() if num_workers is None else num_workers,
        device=device,
    )
    since_flush = 0
    t_first: float | None = None
    n_after_first = 0
    with tqdm(total=len(todo), unit="img", desc="CLIP", disable=not progress) as bar:
        for start, vectors, ok in batches:
            if t_first is None:
                t_first = time.perf_counter()
            else:
                n_after_first += len(vectors)
            batch_items = todo[start : start + len(vectors)]
            for item, vec, good in zip(batch_items, vectors, ok, strict=True):
                if good:
                    pending_ids.append(item.id)
                    pending_sha.append(item.sha256)
                    pending_vecs.append(vec[None, :])
                else:
                    report.failed_ids.append(item.id)
            report.embedded += int(ok.sum())
            since_flush += len(vectors)
            if since_flush >= checkpoint_every:
                flush()
                since_flush = 0
            bar.update(len(vectors))
    if t_first is not None and n_after_first:
        report.images_per_s = n_after_first / (time.perf_counter() - t_first)
    flush()
    if report.failed_ids:
        log.warning(
            "%d images could not be decoded (first: %s)",
            len(report.failed_ids),
            report.failed_ids[:5],
        )
    return report


def _update_cache_child(log_level: int, kwargs: dict[str, Any]) -> EmbedReport:
    setup_logging(log_level)
    return update_cache(**kwargs)


def update_cache_isolated(items: Sequence[EmbedItem], **kwargs: Any) -> EmbedReport:
    """Run ``update_cache`` in a fresh spawned process and return its report.

    torch (and its OpenMP runtime) is then never loaded in the calling process,
    which stays free to use FAISS. Exceptions propagate with their traceback.
    """
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        level = logging.getLogger().getEffectiveLevel()
        future = pool.submit(_update_cache_child, level, {"items": list(items), **kwargs})
        return future.result()
