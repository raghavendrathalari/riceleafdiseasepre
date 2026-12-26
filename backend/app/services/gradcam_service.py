"""Grad-CAM for the loaded Keras models (same algorithm as ml/gradcam.py).

The heat-map shows image regions whose features pushed the model towards its predicted class.
It is a model-explanation aid - it does NOT prove a medical/agronomic diagnosis.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

EXPLANATION_TEXT = ("The highlighted regions represent areas that contributed strongly to the model's prediction. "
                    "Grad-CAM explains the model's behaviour; it does not prove the diagnosis.")


def find_last_conv_layer(model) -> str:
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
        except Exception:
            continue
        if len(shape) == 4 and shape[1] is not None and shape[1] > 1:
            return layer.name
    raise ValueError("No convolutional feature map found in model")


class GradCamExplainer:
    def __init__(self, model, layer_name: str | None = None):
        import keras
        self.layer_name = layer_name if layer_name and _has_layer(model, layer_name) else find_last_conv_layer(model)
        try:
            scores = model.get_layer("head_logits").output  # pre-softmax scores -> stable gradients
        except ValueError:
            scores = model.output
        self._model = keras.Model(model.inputs, [model.get_layer(self.layer_name).output, scores])

    def heatmap(self, x: np.ndarray, class_index: int) -> np.ndarray:
        import tensorflow as tf
        with tf.GradientTape() as tape:
            conv, scores = self._model(tf.convert_to_tensor(x), training=False)
            target = scores[:, class_index]
        grads = tape.gradient(target, conv)
        if grads is None:
            raise RuntimeError("Gradients could not be computed for the selected layer")
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]).numpy()
        peak = float(cam.max())
        return (cam / peak).astype(np.float32) if peak > 1e-8 else np.zeros_like(cam, dtype=np.float32)


def _has_layer(model, name: str) -> bool:
    try:
        model.get_layer(name)
        return True
    except ValueError:
        return False


def _jet(v: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    image = image.convert("RGB")
    hm = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(image.size, Image.Resampling.BICUBIC)
    colored = Image.fromarray(_jet(np.asarray(hm, dtype=np.float32) / 255.0))
    return Image.blend(image, colored, alpha)


def to_data_uri(image: Image.Image, fmt: str = "JPEG", quality: int = 88) -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt, quality=quality) if fmt == "JPEG" else image.save(buf, format=fmt)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")
