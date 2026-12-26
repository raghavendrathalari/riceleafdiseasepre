"""Loading trained models and preparing single images for inference (CLI helpers)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from ml.config import DEFAULT_CLASS_NAMES, MODEL_REGISTRY, metadata_path, model_path
from ml.utils.common import load_json, require_tensorflow


def load_trained_model(model_key: str):
    """Load ``backend/saved_models/<key>.keras``. Raises FileNotFoundError when not trained yet."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_key}'. Choose one of: {', '.join(MODEL_REGISTRY)}")
    path = model_path(model_key)
    if not path.exists():
        raise FileNotFoundError(f"Model not trained yet. Please train the model first: python -m ml.train --model {model_key}")
    tf = require_tensorflow()
    return tf.keras.models.load_model(path, compile=False)


def load_metadata(model_key: str) -> dict:
    return load_json(metadata_path(model_key), default={}) or {}


def class_names_for(model_key: str) -> list:
    return load_metadata(model_key).get("class_names") or list(DEFAULT_CLASS_NAMES)


def preprocess_image_file(path: Path, img_size: int) -> Tuple[np.ndarray, Image.Image]:
    """Return ``(batch float32 [0,255] of shape (1,H,W,3), original PIL image)``."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    resized = img.resize((img_size, img_size), Image.BILINEAR)
    return np.expand_dims(np.asarray(resized, dtype=np.float32), 0), img
