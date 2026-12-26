"""Orchestrates: validate -> preprocess -> predict -> confidence -> top-3 -> Grad-CAM -> history."""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from fastapi import UploadFile
from PIL import Image

from app.config import Settings
from app.database import crud
from app.database.database import Database
from app.services import gradcam_service, image_service
from app.services.disease_service import DiseaseService
from app.services.model_service import LoadedModel, ModelService
from app.services.rice_gate_service import RiceGateService
from app.utils.errors import AppError
from app.utils.preprocessing import preprocess_image

log = logging.getLogger(__name__)

CONFIDENCE_MESSAGES = {
    "high": "High-confidence prediction",
    "moderate": "Moderate-confidence prediction",
    "low": "The model is uncertain. Please upload a clearer image or consult an agricultural expert.",
}
GRADCAM_FAILED_MESSAGE = "The Grad-CAM explanation could not be generated for this image. The prediction itself is still shown."
NOT_A_LEAF_NOTE = ("This installation has no rice-leaf image verifier enabled. Predictions for other images are meaningless.")
RICE_GATE_NOTE = ("A separate image check screens out likely non-rice photos, but can still make mistakes. "
                  "Confirm results with a local agricultural expert.")

# Classes whose validation recall falls below this threshold get an explicit reliability warning.
LOW_RECALL_WARNING_THRESHOLD = 0.70


def confidence_level(prob: float, settings: Settings) -> str:
    if prob >= settings.confidence_high:
        return "high"
    if prob >= settings.confidence_medium:
        return "moderate"
    return "low"


class PredictionService:
    def __init__(self, settings: Settings, models: ModelService, db: Database, diseases: DiseaseService):
        self.settings, self.models, self.db, self.diseases = settings, models, db, diseases
        self.rice_gate = RiceGateService(settings)
        self._metrics_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ helpers
    def _media_url(self, kind: str, filename: str | None) -> str | None:
        return f"/media/{kind}/{filename}" if filename else None

    def _top(self, probs: np.ndarray, class_names: list[str], k: int = 3) -> list[dict]:
        order = np.argsort(probs)[::-1][:k]
        return [{"class": self.diseases.display_name(class_names[i]), "key": class_names[i],
                 "confidence": round(float(probs[i]) * 100, 2)} for i in order]

    def resolve_model(self, requested: str | None) -> LoadedModel:
        key = (requested or "").strip().lower() or self.models.selected_key()
        return self.models.load(key)

    def _per_class_recall(self, model_key: str) -> dict[str, float]:
        """Return {class_key: recall} from the model's saved validation/test metrics (cached)."""
        if model_key in self._metrics_cache:
            return self._metrics_cache[model_key]
        metrics = self.models.metrics(model_key) or {}
        split = metrics.get("test") or metrics.get("validation") or {}
        per_class = split.get("per_class", {})
        recall = {name: float(info.get("recall", 0.0)) for name, info in per_class.items()}
        self._metrics_cache[model_key] = recall
        return recall

    # ------------------------------------------------------------------ main entry
    def predict(self, upload: UploadFile, requested_model: str | None, explain: bool) -> dict[str, Any]:
        validated = image_service.read_and_validate(upload, self.settings)
        self.rice_gate.require_rice_leaf(validated.image)
        loaded = self.resolve_model(requested_model)

        x = preprocess_image(validated.image, loaded.img_size)
        try:
            t0 = time.perf_counter()
            with loaded.lock:
                probs = np.asarray(loaded.model(x, training=False))[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if not np.all(np.isfinite(probs)):
                raise ValueError("non-finite probabilities")
        except Exception:
            log.exception("Inference failed")
            raise AppError(500, "PREDICTION_FAILED", "The prediction could not be completed. Please try another image.") from None

        top_index = int(np.argmax(probs))
        key = loaded.class_names[top_index]
        top_prob = float(probs[top_index])
        top = self._top(probs, loaded.class_names)

        # --- uncertainty checks (never inflate accuracy; only add honest flags) ---
        runner_up_prob = float(np.sort(probs)[::-1][1]) if len(probs) > 1 else 0.0
        margin = top_prob - runner_up_prob
        level = confidence_level(top_prob, self.settings)
        if margin < self.settings.close_margin:
            # Top-2 are close: cap confidence at moderate and flag the ambiguity.
            if level == "high":
                level = "moderate"

        warnings = list(validated.warnings)
        if margin < self.settings.close_margin:
            warnings.append(
                f"The model is not clearly separating '{self.diseases.display_name(key)}' "
                f"from '{top[1]['class']}' (margin {margin * 100:.1f}%). Treat as uncertain."
            )

        # Per-class reliability warning from saved validation/test metrics.
        recall_by_class = self._per_class_recall(loaded.key)
        class_recall = recall_by_class.get(key, 1.0)
        if class_recall < LOW_RECALL_WARNING_THRESHOLD:
            warnings.append(
                f"Historical recall for '{self.diseases.display_name(key)}' is {class_recall * 100:.0f}% "
                f"on held-out data — please confirm with an agricultural expert."
            )

        warnings.append(
            RICE_GATE_NOTE if self.settings.rice_gate_enabled else NOT_A_LEAF_NOTE
        )

        info = self.diseases.get(key)

        gradcam_img: Image.Image | None = None
        explanation = None
        gradcam_available = self.settings.enable_gradcam and not loaded.explainer_failed
        if explain:
            gradcam_img, explanation, extra = self._gradcam(loaded, x, top_index, validated.image)
            gradcam_available = gradcam_img is not None
            if extra:
                warnings.append(extra)

        image_file = image_service.store_original(validated.image, self.settings)
        gradcam_file = image_service.store_gradcam(gradcam_img, self.settings) if gradcam_img else None

        record: dict[str, Any] = {"id": None, "created_at": None}
        saved = False
        if self.db.available:
            try:
                record = crud.create_prediction(
                    self.db, filename=validated.filename, image_file=image_file, gradcam_file=gradcam_file,
                    predicted_class=self.diseases.display_name(key), confidence=top[0]["confidence"],
                    confidence_level=level, top_predictions=top, model_key=loaded.key, model_name=loaded.name)
                saved = True
            except Exception:
                log.exception("Could not save prediction to history")
                warnings.append("The result could not be saved to the history.")

        return {
            **record, "filename": validated.filename, "predicted_class": self.diseases.display_name(key),
            "predicted_class_key": key, "confidence": top[0]["confidence"], "confidence_level": level,
            "confidence_message": CONFIDENCE_MESSAGES[level], "top_predictions": top, "model": loaded.name,
            "model_key": loaded.key, "gradcam_available": gradcam_available,
            "gradcam_image_base64": gradcam_service.to_data_uri(gradcam_img) if gradcam_img else None,
            "gradcam_image_url": self._media_url("gradcam", gradcam_file),
            "original_image_url": self._media_url("images", image_file), "explanation": explanation,
            "warnings": warnings, "disease_info": info, "inference_time_ms": round(elapsed_ms, 2),
            "history_saved": saved, "disclaimer": self.diseases.disclaimer,
        }

    def _gradcam(self, loaded: LoadedModel, x: np.ndarray, class_index: int, original: Image.Image):
        if not self.settings.enable_gradcam:
            return None, None, "Grad-CAM is disabled on this server."
        try:
            with loaded.lock:
                if loaded.explainer is None:
                    loaded.explainer = gradcam_service.GradCamExplainer(loaded.model, loaded.meta.get("gradcam_layer"))
                heat = loaded.explainer.heatmap(x, class_index)
            view = original.copy()
            view.thumbnail((640, 640))
            return gradcam_service.overlay_heatmap(view, heat), gradcam_service.EXPLANATION_TEXT, None
        except Exception:
            loaded.explainer_failed = True
            log.exception("Grad-CAM failed for model %s", loaded.key)
            return None, None, GRADCAM_FAILED_MESSAGE

    # ------------------------------------------------------------------ history
    def history_item(self, rec: dict) -> dict:
        info_name = rec["predicted_class"]
        info = self.diseases.get(info_name)
        return {"id": rec["id"], "filename": rec["filename"], "predicted_class": rec["predicted_class"],
                "predicted_class_key": info["key"] if info else info_name.lower().replace(" ", "_"),
                "confidence": rec["confidence"], "confidence_level": rec["confidence_level"],
                "model": rec["model_name"], "model_key": rec["model_key"], "created_at": rec["created_at"],
                "original_image_url": self._media_url("images", rec["image_file"])}

    def history_detail(self, rec: dict) -> dict:
        item = self.history_item(rec)
        info = self.diseases.get(item["predicted_class_key"])
        level = rec["confidence_level"]
        return {
            **{k: item[k] for k in ("id", "filename", "predicted_class", "predicted_class_key", "confidence",
                                    "confidence_level", "model", "model_key", "created_at", "original_image_url")},
            "confidence_message": CONFIDENCE_MESSAGES.get(level, ""), "top_predictions": rec["top_predictions"],
            "gradcam_available": bool(rec["gradcam_file"]), "gradcam_image_base64": None,
            "gradcam_image_url": self._media_url("gradcam", rec["gradcam_file"]),
            "explanation": gradcam_service.EXPLANATION_TEXT if rec["gradcam_file"] else None,
            "warnings": [], "disease_info": info, "inference_time_ms": None, "history_saved": True,
            "disclaimer": self.diseases.disclaimer,
        }
