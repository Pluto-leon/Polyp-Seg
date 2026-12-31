"""TOML configuration loading and validation for Polyp-Seg."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib
from typing import Any

VALID_MIXED_PRECISIONS = frozenset({"no", "fp16", "bf16"})
ENCODER_STRIDE = 32


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    """Dataset source, local PNG export directory, and split parameters."""

    dataset_name: str = "kowndinya23/Kvasir-SEG"
    data_dir: str = "data/kvasir_seg"
    image_size: int = 256
    val_size: int = 100
    seed: int = 42


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """ResNet34-UNet model settings."""

    image_size: int = 256
    pretrained: bool = True
    dropout: float = 0.1


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    """Training hyperparameters, loss weights, and validation settings."""

    output_dir: str = "checkpoints/resnet34_unet"
    seed: int = 42
    epochs: int = 40
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    mixed_precision: str = "bf16"
    num_workers: int = 0
    preload_ram: bool = True
    threshold: float = 0.5
    preview_every: int = 5


@dataclass(frozen=True, kw_only=True)
class ProjectConfig:
    """Full Polyp-Seg experiment configuration."""

    data: DataConfig
    model: ModelConfig
    train: TrainConfig


def _merge_section(raw: dict[str, Any], defaults: dict[str, Any], *, section: str) -> dict[str, Any]:
    unknown = set(raw.keys()) - set(defaults.keys())
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section}]: {sorted(unknown)}")
    return {**defaults, **raw}


def _validate_data(data: DataConfig) -> None:
    if data.image_size <= 0 or data.image_size % ENCODER_STRIDE != 0:
        raise ValueError(f"data.image_size must be a positive multiple of {ENCODER_STRIDE}")
    if data.val_size <= 0:
        raise ValueError("data.val_size must be positive")


def _validate_model(model: ModelConfig, *, data_image_size: int) -> None:
    if model.image_size != data_image_size:
        raise ValueError("model.image_size must match data.image_size")
    if not (0.0 <= model.dropout < 1.0):
        raise ValueError("model.dropout must be in [0.0, 1.0)")


def _validate_train_schedule(train: TrainConfig) -> None:
    if train.epochs <= 0 or train.batch_size <= 0 or train.preview_every <= 0:
        raise ValueError("epochs, batch_size, and preview_every must be positive")
    if train.mixed_precision not in VALID_MIXED_PRECISIONS:
        raise ValueError(f"mixed_precision must be one of {sorted(VALID_MIXED_PRECISIONS)}")


def _validate_train_weights(train: TrainConfig) -> None:
    if train.learning_rate <= 0 or train.weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay non-negative")
    if train.bce_weight < 0 or train.dice_weight < 0:
        raise ValueError("bce_weight and dice_weight must be non-negative")
    if (train.bce_weight + train.dice_weight) <= 0:
        raise ValueError("bce_weight + dice_weight must be positive")
    if not (0.0 < train.threshold < 1.0):
        raise ValueError("train.threshold must be strictly in (0.0, 1.0)")


def _validate_train(train: TrainConfig) -> None:
    _validate_train_schedule(train)
    _validate_train_weights(train)


def validate_config(cfg: ProjectConfig) -> ProjectConfig:
    """Validate all config sections and cross-field constraints."""
    _validate_data(cfg.data)
    _validate_model(cfg.model, data_image_size=cfg.data.image_size)
    _validate_train(cfg.train)
    return cfg


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a TOML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("rb") as handle:
        raw = tomllib.load(handle)
    unknown_sections = set(raw.keys()) - {"data", "model", "train"}
    if unknown_sections:
        raise ValueError(f"Unknown config section(s): {sorted(unknown_sections)}")

    cfg = ProjectConfig(
        data=DataConfig(**_merge_section(raw.get("data", {}), asdict(DataConfig()), section="data")),
        model=ModelConfig(**_merge_section(raw.get("model", {}), asdict(ModelConfig()), section="model")),
        train=TrainConfig(**_merge_section(raw.get("train", {}), asdict(TrainConfig()), section="train")),
    )
    return validate_config(cfg)


def config_to_dict(cfg: ProjectConfig) -> dict[str, Any]:
    """Convert ProjectConfig to plain nested dictionaries."""
    return asdict(cfg)
