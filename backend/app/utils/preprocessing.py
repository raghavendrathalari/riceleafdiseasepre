"""Image -> model input. Must match ml/predict.py and the training pipeline:
RGB, bilinear (anti-aliased) resize to img_size x img_size, float32 pixels in [0, 255].
Rescaling / normalisation happens *inside* the models."""
from __future__ import annotations

import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image, img_size: int) -> np.ndarray:
    resized = image.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)[None, ...]
