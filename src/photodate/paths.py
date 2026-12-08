"""Canonical filesystem locations.

Large binary artefacts (images, embeddings, checkpoints) live under ``data/``
and ``checkpoints/``, both git-ignored. Small, reviewable outputs (metadata
CSVs, result tables, figures) live under ``metadata/`` and ``results/`` and are
committed. ``PHOTODATE_DATA_DIR`` relocates the data directory, e.g. to an
external drive.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "configs"
METADATA_DIR = PROJECT_ROOT / "metadata"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

DATA_DIR = Path(os.environ.get("PHOTODATE_DATA_DIR", PROJECT_ROOT / "data")).expanduser()
IMAGES_DIR = DATA_DIR / "images"  # images/<source>/<id>.jpg, 256px short side
CACHE_DIR = DATA_DIR / "cache"  # raw API responses, resumable-download state
EMBEDDINGS_DIR = DATA_DIR / "embeddings"  # CLIP features (.npy) keyed by photo id

HUMAN_BASELINE_DIR = RESULTS_DIR / "human_baseline"  # Stage 2 human baseline outputs
BASELINES_DIR = RESULTS_DIR / "baselines"  # Stage 3 baseline outputs
STUDY_DIR = RESULTS_DIR / "finetune"  # Stage 4 fine-tuning study outputs
ANALYSIS_DIR = RESULTS_DIR / "analysis"  # Stage 5 tables
DATE_FLAGS_PATH = METADATA_DIR / "test_date_flags.csv"  # written years in test photos
LOGS_DIR = DATA_DIR / "logs"  # long-running job logs


def image_path(source: str, photo_id: str) -> Path:
    """Where the processed JPEG for ``photo_id`` from ``source`` is stored."""
    return IMAGES_DIR / source / f"{photo_id}.jpg"


def human_sample_path(directory: Path = HUMAN_BASELINE_DIR) -> Path:
    """The persisted human-baseline sample: columns ``order, photo_id``."""
    return directory / "sample.csv"


def human_guesses_path(directory: Path = HUMAN_BASELINE_DIR) -> Path:
    """The human-baseline guesses: columns ``order, photo_id, guess_year, seconds``."""
    return directory / "guesses.csv"


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for directory in (
        METADATA_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        CHECKPOINT_DIR,
        IMAGES_DIR,
        CACHE_DIR,
        EMBEDDINGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
