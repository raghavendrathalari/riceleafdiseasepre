"""Central configuration for the ML pipeline.

All important training / augmentation parameters live here as dataclasses and can
be overridden from the command line (see ``add_dataclass_args`` / ``apply_args``)
or from a JSON file passed with ``--config``.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("RICE_DATA_DIR", PROJECT_ROOT / "data"))
SAVED_MODELS_DIR = Path(os.getenv("SAVED_MODELS_DIR", PROJECT_ROOT / "backend" / "saved_models"))
OUTPUTS_DIR = Path(os.getenv("OUTPUTS_DIR", PROJECT_ROOT / "backend" / "outputs"))


def default_train_data_dir() -> Path:
    """Prefer the 7-class field_study dataset (includes 'healthy') when present."""
    if "RICE_DATA_DIR" in os.environ:
        return DATA_DIR
    field_dir = DATA_DIR / "field_study"
    if (field_dir / "train").is_dir() and (field_dir / "validation").is_dir():
        return field_dir
    return DATA_DIR

# Default field-study taxonomy; actual model classes come from its prepared dataset.
DEFAULT_CLASSES = [
    "bacterial_leaf_blight", "blast", "brown_spot", "healthy", "leaf_smut", "sheath_blight", "tungro",
]

# model_key -> display name. The keys are used for folder names everywhere.
MODEL_NAMES = {
    "litecnn": "RiceLeaf-LiteCNN",
    "mobilenetv3": "MobileNetV3",
    "efficientnetb0": "EfficientNetB0",
}
TRANSFER_MODELS = ("mobilenetv3", "efficientnetb0")

# Metrics usable to pick the "best" model (key inside the flat comparison rows).
SELECTABLE_METRICS = (
    "test_f1_macro", "test_accuracy", "test_f1_weighted",
    "test_precision_macro", "test_recall_macro", "val_accuracy",
)


@dataclass
class AugmentationConfig:
    """Realistic, mild augmentation for leaf photographs (train split only)."""

    enabled: bool = True
    horizontal_flip: bool = True
    vertical_flip: bool = True          # leaves have no canonical "up" in close-up photos
    rotation_degrees: float = 20.0      # +/- degrees
    width_shift: float = 0.10           # fraction of width  (random translation)
    height_shift: float = 0.10          # fraction of height (random translation)
    zoom: float = 0.15                  # +/- zoom fraction
    brightness: float = 0.15            # +/- brightness fraction
    contrast: float = 0.15              # +/- contrast fraction


@dataclass
class TrainConfig:
    data_dir: str = field(default_factory=lambda: str(default_train_data_dir()))
    img_size: int = 224
    batch_size: int = 32
    epochs: int = 40                    # LiteCNN epochs / transfer "frozen" phase uses frozen_epochs
    learning_rate: float = 1e-3
    frozen_epochs: int = 8              # transfer learning: head-only training
    finetune_epochs: int = 20           # transfer learning: fine-tuning phase
    finetune_learning_rate: float = 1e-4
    unfreeze_layers: int = 80           # last N (non-BatchNorm) layers to unfreeze; <=0 = all
    dropout: float = 0.3
    patience: int = 7                   # early stopping patience
    lr_patience: int = 3                # ReduceLROnPlateau patience
    lr_factor: float = 0.5
    min_lr: float = 1e-7
    monitor: str = "val_loss"
    seed: int = 42
    label_mode: str = "categorical"     # "int" -> sparse CE, "categorical" -> one-hot + categorical CE
    label_smoothing: float = 0.05       # smoothing applied when label_mode == "categorical"
    class_weights: bool = True          # balanced class weights for imbalanced datasets
    class_weight_power: float = 0.5     # exponent for inverse-frequency weights (0.5 = sqrt damping)
    pretrained: bool = True             # ImageNet weights for transfer models
    require_pretrained: bool = False    # fail instead of falling back to random init
    resume: bool = False                # resume from _checkpoint/best.keras if present
    mobilenet_variant: str = "small"    # "small" | "large"
    val_split: float = 0.15             # only used when auto-preparing a class-folder dataset
    test_split: float = 0.15
    auto_prepare: bool = True
    near_duplicate_distance: int = 2    # dHash Hamming distance treated as "near duplicate"
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- CLI helpers
def _cli_name(prefix: str, name: str) -> str:
    return "--" + (prefix + name).replace("_", "-")


def add_dataclass_args(parser: argparse.ArgumentParser, cls: type, prefix: str = "") -> None:
    """Add one ``--option`` per scalar dataclass field (nested dataclasses get ``--aug-`` prefix)."""
    defaults = cls()
    for f in fields(cls):
        value = getattr(defaults, f.name)
        if is_dataclass(value):
            add_dataclass_args(parser, type(value), prefix="aug-")
            continue
        flag = _cli_name(prefix, f.name)
        dest = (prefix.replace("-", "_") + f.name)
        if isinstance(value, bool):
            parser.add_argument(flag, dest=dest, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(flag, dest=dest, type=type(value), default=None)


def apply_args(cfg: Any, args: argparse.Namespace, prefix: str = "") -> Any:
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if is_dataclass(value):
            apply_args(value, args, prefix="aug_")
            continue
        override = getattr(args, prefix + f.name, None)
        if override is not None:
            setattr(cfg, f.name, override)
    return cfg


def _merge_dict(cfg: Any, data: dict[str, Any]) -> None:
    for key, val in data.items():
        if not hasattr(cfg, key):
            raise KeyError(f"Unknown config key: {key}")
        cur = getattr(cfg, key)
        if is_dataclass(cur) and isinstance(val, dict):
            _merge_dict(cur, val)
        else:
            setattr(cfg, key, val)


def build_config(args: argparse.Namespace) -> TrainConfig:
    """defaults  <-  optional JSON file (--config)  <-  explicit CLI flags."""
    cfg = TrainConfig()
    cfg_path = getattr(args, "config", None)
    if cfg_path:
        _merge_dict(cfg, json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    apply_args(cfg, args)
    return cfg


def make_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", help="Optional JSON file with config overrides")
    add_dataclass_args(parser, TrainConfig)
    return parser
