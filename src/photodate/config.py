"""Typed, validated access to the YAML configuration files in ``configs/``.

Every tunable number used by the pipeline lives in a YAML file so that data
decisions are reviewable in one place and diffable in git.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from photodate.paths import CONFIG_DIR


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LabelConfig(_Strict):
    min_year: int = Field(ge=1800)
    max_year: int = Field(le=2100)
    max_range_span: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> LabelConfig:
        if self.min_year >= self.max_year:
            raise ValueError("labels.min_year must be < labels.max_year")
        return self

    @property
    def decades(self) -> list[int]:
        """All decade start years covered by the label range, ascending."""
        first = self.min_year - self.min_year % 10
        return list(range(first, self.max_year + 1, 10))


class ImageConfig(_Strict):
    short_side: int = Field(gt=0)
    min_source_short_side: int = Field(gt=0)
    jpeg_quality: int = Field(ge=50, le=100)
    max_aspect_ratio: float = Field(ge=1.0)


class DownloadConfig(_Strict):
    target_per_decade_per_source: int = Field(gt=0)
    http_timeout_s: float = Field(gt=0)
    max_retries: int = Field(ge=0)
    backoff_factor: float = Field(ge=0)


class LocConfig(_Strict):
    api_base: HttpUrl
    min_interval_s: float = Field(ge=0)
    image_workers: int = Field(ge=1)
    max_collection_share: float = Field(gt=0, le=1)


class WikimediaConfig(_Strict):
    api_base: HttpUrl
    min_interval_s: float = Field(ge=0)
    max_depth: int = Field(ge=0)
    page_size: int = Field(ge=1, le=500)
    max_saved_per_category: int = Field(ge=1)
    thumb_workers: int = Field(ge=1, le=2)
    thumb_min_interval_s: float = Field(ge=0)
    contact_url: HttpUrl


class SourcesConfig(_Strict):
    loc: LocConfig
    wikimedia: WikimediaConfig


class DedupConfig(_Strict):
    clip_model: str
    clip_pretrained: str
    duplicate_threshold: float = Field(gt=0, le=1)
    group_threshold: float = Field(gt=0, le=1)
    batch_size: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_thresholds(self) -> DedupConfig:
        if self.group_threshold > self.duplicate_threshold:
            raise ValueError("dedup.group_threshold must be <= dedup.duplicate_threshold")
        return self


class SplitConfig(_Strict):
    test_per_decade_max: int = Field(gt=0)
    test_per_decade_min: int = Field(gt=0)
    test_max_fraction: float = Field(gt=0, lt=1)
    val_fraction: float = Field(gt=0, lt=1)
    max_eval_group_size: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_bounds(self) -> SplitConfig:
        if self.test_per_decade_min > self.test_per_decade_max:
            raise ValueError("split.test_per_decade_min must be <= test_per_decade_max")
        return self


class DataConfig(_Strict):
    seed: int
    labels: LabelConfig
    images: ImageConfig
    download: DownloadConfig
    sources: SourcesConfig
    dedup: DedupConfig
    split: SplitConfig


def load_yaml(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


@lru_cache(maxsize=4)
def load_data_config(path: Path | None = None) -> DataConfig:
    """Load and validate ``configs/data.yaml`` (or an explicit path)."""
    return DataConfig.model_validate(load_yaml(path or CONFIG_DIR / "data.yaml"))


class HumanBaselineConfig(_Strict):
    """``configs/human_baseline.yaml``: the Stage 2 human-baseline tool."""

    n_photos: int = Field(gt=0)
    seed: int
    # Loopback only: the tool serves test-set photos and accepts writes.
    host: Literal["127.0.0.1"]
    port: int = Field(ge=1, le=65535)


@lru_cache(maxsize=4)
def load_human_baseline_config(path: Path | None = None) -> HumanBaselineConfig:
    """Load and validate ``configs/human_baseline.yaml`` (or an explicit path)."""
    return HumanBaselineConfig.model_validate(load_yaml(path or CONFIG_DIR / "human_baseline.yaml"))


Backbone = Literal["resnet50", "convnext_tiny", "clip_vitb32"]


class BackboneConfig(_Strict):
    timm_name: str
    # Dotted submodule paths trained in "last_block" runs (plus the new head).
    last_block: tuple[str, ...] = Field(min_length=1)
    # Backbone learning rates tried with full fine-tuning; the head uses
    # lr * optimizer.head_lr_mult.
    lr_grid: tuple[float, ...] = Field(min_length=1)


class OptimizerConfig(_Strict):
    weight_decay: float = Field(ge=0)
    head_lr_mult: float = Field(gt=0)
    warmup_fraction: float = Field(ge=0, lt=1)
    grad_clip_norm: float = Field(gt=0)


class AugmentConfig(_Strict):
    crop_scale_min: float = Field(gt=0, le=1)
    hflip: bool
    grayscale_p: float = Field(ge=0, le=1)


class RegressionConfig(_Strict):
    center_year: float
    scale_years: float = Field(gt=0)
    smooth_l1_beta: float = Field(gt=0)


class StudyConfig(_Strict):
    tune_fraction: float = Field(gt=0, le=1)
    tune_epochs: int = Field(ge=1)
    full_epochs: int = Field(ge=1)
    learning_curve_fractions: tuple[float, ...] = Field(min_length=1)
    frozen_head_lr_grid: tuple[float, ...] = Field(min_length=1)
    last_block_lr_mults: tuple[float, ...] = Field(min_length=1)
    extend_lr_grid_at_edge: bool
    timing_warmup_steps: int = Field(ge=0)
    timing_steps: int = Field(ge=1)
    retries: int = Field(ge=0)


class RobustnessConfig(_Strict):
    """Extra final runs: training-seed spread and held-out archives."""

    base_runs: dict[str, str]  # name -> run id of a finished final run
    extra_seeds: tuple[int, ...]
    holdout_run: str
    holdout_source: str
    holdout_folds: int = Field(ge=2)

    @model_validator(mode="after")
    def _check(self) -> RobustnessConfig:
        if self.holdout_run not in self.base_runs:
            raise ValueError(f"holdout_run {self.holdout_run!r} is not in base_runs")
        if len(set(self.extra_seeds)) != len(self.extra_seeds):
            raise ValueError("extra_seeds has duplicates")
        return self


class TrainConfig(_Strict):
    """``configs/train.yaml``: the Stage 4 fine-tuning study."""

    seed: int
    image_size: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    eval_batch_size: int = Field(gt=0)
    loader_threads: int = Field(ge=1)
    prefetch_batches: int = Field(ge=1)
    amp_bf16: bool
    optimizer: OptimizerConfig
    augment: AugmentConfig
    regression: RegressionConfig
    backbones: dict[Backbone, BackboneConfig]
    study: StudyConfig
    robustness: RobustnessConfig


@lru_cache(maxsize=4)
def load_train_config(path: Path | None = None) -> TrainConfig:
    """Load and validate ``configs/train.yaml`` (or an explicit path)."""
    return TrainConfig.model_validate(load_yaml(path or CONFIG_DIR / "train.yaml"))


KnnWeighting = Literal["uniform", "similarity"]


def _check_grid(name: str, values: tuple[float, ...], *, positive: bool = True) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicates: {values}")
    if positive and any(v <= 0 for v in values):
        raise ValueError(f"{name} values must be > 0: {values}")


class RidgeGridConfig(_Strict):
    alphas: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> RidgeGridConfig:
        _check_grid("ridge.alphas", self.alphas)
        return self


class LogisticGridConfig(_Strict):
    cs: tuple[float, ...] = Field(min_length=1)
    max_iter: int = Field(gt=0)
    tol: float = Field(gt=0)
    decade_midpoint_offset: float = Field(ge=0, lt=10)

    @model_validator(mode="after")
    def _check(self) -> LogisticGridConfig:
        _check_grid("logistic.cs", self.cs)
        return self


class KnnGridConfig(_Strict):
    ks: tuple[int, ...] = Field(min_length=1)
    weightings: tuple[KnnWeighting, ...] = Field(min_length=1)
    chunk_size: int = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> KnnGridConfig:
        _check_grid("knn.ks", tuple(float(k) for k in self.ks))
        if len(set(self.weightings)) != len(self.weightings):
            raise ValueError(f"knn.weightings contains duplicates: {self.weightings}")
        return self


class ForestGridConfig(_Strict):
    n_estimators: int = Field(gt=0)
    max_depths: tuple[int | None, ...] = Field(min_length=1)
    min_samples_leafs: tuple[int, ...] = Field(min_length=1)
    max_features: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> ForestGridConfig:
        if len(set(self.max_depths)) != len(self.max_depths):
            raise ValueError(f"random_forest.max_depths contains duplicates: {self.max_depths}")
        if any(d is not None and d < 1 for d in self.max_depths):
            raise ValueError("random_forest.max_depths must be >= 1 or null")
        _check_grid("random_forest.min_samples_leafs", tuple(map(float, self.min_samples_leafs)))
        return self


class ImageStatsConfig(_Strict):
    chunksize: int = Field(gt=0)
    checkpoint_every: int = Field(gt=0)


class BootstrapConfig(_Strict):
    n_resamples: int = Field(gt=0)
    level: float = Field(gt=0, lt=1)
    seed: int


class BaselinesConfig(_Strict):
    """``configs/baselines.yaml``: the Stage 3 baselines."""

    seed: int
    n_jobs: int = Field(ge=1)
    clip_to_label_range: bool
    ridge: RidgeGridConfig
    logistic: LogisticGridConfig
    knn: KnnGridConfig
    random_forest: ForestGridConfig
    image_stats: ImageStatsConfig
    bootstrap: BootstrapConfig


@lru_cache(maxsize=4)
def load_baselines_config(path: Path | None = None) -> BaselinesConfig:
    """Load and validate ``configs/baselines.yaml`` (or an explicit path)."""
    return BaselinesConfig.model_validate(load_yaml(path or CONFIG_DIR / "baselines.yaml"))


class ModelSourceConfig(_Strict):
    """One model's test predictions: a CSV under ``results/`` and its column."""

    path: str
    column: str
    label: str
    id_column: str = "id"
    partial: bool = False  # True when the model predicted only some test photos


class CollectionsConfig(_Strict):
    min_test_photos: int = Field(gt=0)
    min_train_photos: int = Field(gt=0)


class GalleryConfig(_Strict):
    per_side: int = Field(gt=0)
    rights_prefixes: tuple[str, ...]


class OcrConfig(_Strict):
    min_year: int
    max_year: int
    upscales: tuple[int, ...] = Field(min_length=1)
    min_confidence: float = Field(ge=0, le=1)
    match_tolerance_years: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> OcrConfig:
        if self.min_year >= self.max_year:
            raise ValueError("ocr.min_year must be below ocr.max_year")
        if any(factor < 1 for factor in self.upscales):
            raise ValueError(f"ocr.upscales must all be >= 1: {self.upscales}")
        if len(set(self.upscales)) != len(self.upscales):
            raise ValueError(f"ocr.upscales contains duplicates: {self.upscales}")
        return self


class AnalysisConfig(_Strict):
    """``configs/analysis.yaml``: the Stage 5 results analysis."""

    bootstrap: BootstrapConfig
    models: dict[str, ModelSourceConfig]
    grayscale: dict[str, str]
    reference: str
    comparisons: tuple[str, ...]
    collections: CollectionsConfig
    gallery: GalleryConfig
    ocr: OcrConfig

    @model_validator(mode="after")
    def _check(self) -> AnalysisConfig:
        named = {self.reference, *self.comparisons, *self.grayscale}
        unknown = sorted(named - set(self.models))
        if unknown:
            raise ValueError(f"unknown model names: {unknown}")
        if self.reference in self.comparisons:
            raise ValueError("the reference model cannot be compared with itself")
        return self


@lru_cache(maxsize=4)
def load_analysis_config(path: Path | None = None) -> AnalysisConfig:
    """Load and validate ``configs/analysis.yaml`` (or an explicit path)."""
    return AnalysisConfig.model_validate(load_yaml(path or CONFIG_DIR / "analysis.yaml"))
