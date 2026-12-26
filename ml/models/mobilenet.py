"""MobileNetV3 transfer-learning model (ImageNet weights, Keras applications)."""
from __future__ import annotations

import keras

from ml.models.common import attach_head, build_base_with_fallback


def build_mobilenetv3(input_shape=(224, 224, 3), num_classes=5, dropout=0.3, pretrained=True,
                      require_pretrained=False, variant="small") -> tuple[keras.Model, bool]:
    app = keras.applications.MobileNetV3Large if variant == "large" else keras.applications.MobileNetV3Small

    def builder(weights):
        # include_preprocessing=True -> the network expects raw 0-255 pixels, like all our models.
        return app(input_shape=input_shape, include_top=False, weights=weights, include_preprocessing=True)

    base, used_pretrained = build_base_with_fallback(builder, pretrained, require_pretrained)
    return attach_head(base, num_classes, dropout, name=f"MobileNetV3{variant.capitalize()}"), used_pretrained
