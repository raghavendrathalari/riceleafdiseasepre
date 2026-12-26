"""EfficientNetB0 transfer-learning model (ImageNet weights, Keras applications)."""
from __future__ import annotations

import keras

from ml.models.common import attach_head, build_base_with_fallback


def build_efficientnetb0(input_shape=(224, 224, 3), num_classes=5, dropout=0.3, pretrained=True,
                         require_pretrained=False) -> tuple[keras.Model, bool]:
    def builder(weights):
        # EfficientNet (Keras 3) embeds Rescaling + Normalization and expects raw 0-255 pixels.
        return keras.applications.EfficientNetB0(input_shape=input_shape, include_top=False, weights=weights)

    base, used_pretrained = build_base_with_fallback(builder, pretrained, require_pretrained)
    return attach_head(base, num_classes, dropout, name="EfficientNetB0"), used_pretrained
