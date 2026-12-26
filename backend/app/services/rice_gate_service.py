"""Fail-closed rice-leaf vs. non-rice image verification."""
from __future__ import annotations

import json
import logging
import threading
from typing import Any

import numpy as np
from PIL import Image

from app.config import Settings
from app.utils.errors import AppError
from app.utils.preprocessing import preprocess_image

log = logging.getLogger(__name__)


class RiceGateService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_path = settings.saved_models_dir / "rice_leaf_gate" / "model.keras"
        self.metadata_path = settings.saved_models_dir / "rice_leaf_gate" / "metadata.json"
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._threshold: float | None = None
        self._positive_index: int | None = None
        self._img_size: int | None = None

    def _load(self) -> tuple[Any, float, int, int]:
        if self._model is not None:
            return self._model, self._threshold, self._positive_index, self._img_size
        with self._lock:
            if self._model is not None:
                return self._model, self._threshold, self._positive_index, self._img_size
            if not self.model_path.is_file() or not self.metadata_path.is_file():
                raise AppError(
                    503,
                    "IMAGE_GATE_NOT_READY",
                    "Rice-image verification is not trained yet. Please train the image verifier before analyzing photos.",
                )
            try:
                metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                classes = metadata["class_names"]
                positive_index = int(metadata["rice_class_index"])
                threshold = float(metadata["rice_acceptance_threshold"])
                img_size = int(metadata["img_size"])
                if classes[positive_index] != "rice_leaf" or not 0.0 <= threshold <= 1.0 or img_size < 32:
                    raise ValueError("invalid image-gate metadata")
                import keras

                model = keras.models.load_model(self.model_path, compile=False)
                if int(model.output_shape[-1]) != len(classes):
                    raise ValueError("model output size does not match image-gate metadata")
            except Exception:
                log.exception("Failed to load rice image verifier")
                raise AppError(
                    503,
                    "IMAGE_GATE_LOAD_FAILED",
                    "Rice-image verification could not be loaded. Please check or retrain the verifier.",
                ) from None
            self._model = model
            self._threshold = threshold
            self._positive_index = positive_index
            self._img_size = img_size
            return model, threshold, positive_index, img_size

    def require_rice_leaf(self, image: Image.Image) -> float | None:
        if not self.settings.rice_gate_enabled:
            return None
        model, threshold, positive_index, img_size = self._load()
        try:
            batch = preprocess_image(image, img_size)
            with self._lock:
                probabilities = np.asarray(model(batch, training=False))[0]
            rice_probability = float(probabilities[positive_index])
            if not np.all(np.isfinite(probabilities)) or not 0.0 <= rice_probability <= 1.0:
                raise ValueError("non-finite or invalid image-gate probabilities")
        except Exception:
            log.exception("Rice image verification failed")
            raise AppError(
                500,
                "IMAGE_GATE_FAILED",
                "The image could not be verified. Please try again with a clear rice-leaf photo.",
            ) from None
        if rice_probability < threshold:
            raise AppError(
                422,
                "NOT_RICE_LEAF",
                "This photo does not appear to show a rice leaf. Upload a clear close-up of one rice leaf and try again.",
            )
        return rice_probability
