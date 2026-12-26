"""Helpers shared by all model builders.

Design rule: every model is a *flat* Keras functional model that takes raw pixels in the
range 0-255 (each model embeds its own rescaling / preprocessing) and ends with

    ... -> GlobalAveragePooling2D (head_gap) -> Dropout -> Dense (head_logits) -> Softmax (head_softmax)

Flat graphs + named head layers make Grad-CAM trivial and robust: the last 4-D layer is the
final convolutional feature map and ``head_logits`` gives the pre-softmax class scores.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

import keras
from keras import layers

log = logging.getLogger(__name__)

HEAD_PREFIX = "head_"


def attach_head(base: keras.Model, num_classes: int, dropout: float, name: str) -> keras.Model:
    x = layers.GlobalAveragePooling2D(name="head_gap")(base.output)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    logits = layers.Dense(num_classes, kernel_regularizer=keras.regularizers.l2(1e-4), name="head_logits")(x)
    probs = layers.Softmax(name="head_softmax")(logits)
    return keras.Model(base.input, probs, name=name)


def build_base_with_fallback(builder: Callable[[str | None], keras.Model], pretrained: bool,
                             require_pretrained: bool) -> tuple[keras.Model, bool]:
    """Try ImageNet weights; fall back to random init (clearly logged) if unavailable."""
    if pretrained:
        try:
            return builder("imagenet"), True
        except Exception as exc:  # no internet / blocked download / incompatible cache
            if require_pretrained:
                raise RuntimeError(
                    "Could not load ImageNet weights and --require-pretrained is set. "
                    f"Check your internet connection. Original error: {exc}") from exc
            log.warning("Could not load ImageNet weights (%s). FALLING BACK TO RANDOM INITIALISATION - "
                        "results will differ from true transfer learning.", exc)
    return builder(None), False


def is_head_layer(layer: keras.layers.Layer) -> bool:
    return layer.name.startswith(HEAD_PREFIX)


def freeze_base(model: keras.Model) -> None:
    for layer in model.layers:
        layer.trainable = is_head_layer(layer)


def unfreeze_last_layers(model: keras.Model, n: int) -> int:
    """Unfreeze the last ``n`` base layers (all if n <= 0). BatchNorm stays frozen (best practice)."""
    base_layers = [l for l in model.layers if not is_head_layer(l)]
    target = base_layers if n <= 0 else base_layers[-n:]
    count = 0
    for layer in target:
        if isinstance(layer, layers.BatchNormalization):
            continue
        layer.trainable = True
        count += 1
    return count


def find_last_conv_layer(model: keras.Model) -> str:
    """Name of the last layer whose output is a 4-D feature map (batch, h, w, channels)."""
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
        except Exception:
            continue
        if len(shape) == 4 and shape[1] is not None and shape[1] > 1:
            return layer.name
    raise ValueError("No 4-D convolutional feature map found in this model")


def count_params(model: keras.Model) -> dict[str, int]:
    total = int(model.count_params())
    trainable = int(sum(int(keras.ops.prod(w.shape)) for w in model.trainable_weights))
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}
