"""Model factory: ``build_model(model_key, ...)`` -> (keras.Model, used_pretrained_weights)."""
from __future__ import annotations

from ml.config import MODEL_NAMES, TrainConfig


def build_model(model_key: str, num_classes: int, cfg: TrainConfig):
    shape = (cfg.img_size, cfg.img_size, 3)
    if model_key == "litecnn":
        from ml.models.riceleaf_litecnn import build_litecnn
        return build_litecnn(shape, num_classes, cfg.dropout), False
    if model_key == "mobilenetv3":
        from ml.models.mobilenet import build_mobilenetv3
        return build_mobilenetv3(shape, num_classes, cfg.dropout, cfg.pretrained,
                                 cfg.require_pretrained, cfg.mobilenet_variant)
    if model_key == "efficientnetb0":
        from ml.models.efficientnet import build_efficientnetb0
        return build_efficientnetb0(shape, num_classes, cfg.dropout, cfg.pretrained, cfg.require_pretrained)
    raise ValueError(f"Unknown model '{model_key}'. Choose from: {', '.join(MODEL_NAMES)}")
