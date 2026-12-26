"""Model registry: discovers trained models, lazily loads them, remembers the selected model.

Layout expected on disk (written by the ML training scripts):
    saved_models/<model_key>/model.keras
    saved_models/<model_key>/metadata.json
    outputs/<model_key>/metrics.json           (optional, from evaluation)
    outputs/best_model.json                    (optional, from compare_models)
If nothing has been trained the API still starts and reports "Model not trained yet".
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from app.config import MODEL_KEYS, Settings
from app.utils.errors import MODEL_NOT_TRAINED_MESSAGE, AppError

log = logging.getLogger(__name__)

SUPPORTED_CLASS_NAMES = frozenset({
    "bacterial_leaf_blight", "blast", "brown_spot", "healthy",
    "leaf_smut", "sheath_blight", "tungro",
})
UNSUPPORTED_MODEL_MESSAGE = (
    "This model was not trained for the full rice-leaf class list, including healthy leaves. "
    "Retrain it with all seven classes before using it for predictions."
)


@dataclass
class LoadedModel:
    key: str
    name: str
    model: Any
    meta: dict
    lock: threading.Lock = field(default_factory=threading.Lock)
    explainer: Any = None
    explainer_failed: bool = False

    @property
    def class_names(self) -> list[str]:
        return self.meta["class_names"]

    @property
    def img_size(self) -> int:
        return int(self.meta["img_size"])


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class ModelService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._loaded: dict[str, LoadedModel] = {}
        self._load_lock = threading.Lock()
        state = _read_json(settings.state_file) or {}
        self._selected: str | None = state.get("selected_model") if state.get("selected_model") in MODEL_KEYS else None

    # ---- discovery ---------------------------------------------------------------------------
    def model_path(self, key: str) -> Path:
        return self.settings.saved_models_dir / key / "model.keras"

    def metadata(self, key: str) -> dict | None:
        return _read_json(self.settings.saved_models_dir / key / "metadata.json")

    def metrics(self, key: str) -> dict | None:
        return _read_json(self.settings.outputs_dir / key / "metrics.json")

    def _supports_taxonomy(self, key: str) -> bool:
        metadata = self.metadata(key)
        class_names = metadata.get("class_names") if isinstance(metadata, dict) else None
        return (
            isinstance(class_names, list)
            and len(class_names) == len(SUPPORTED_CLASS_NAMES)
            and len(set(class_names)) == len(class_names)
            and set(class_names) == SUPPORTED_CLASS_NAMES
        )

    def available_keys(self) -> list[str]:
        return [
            k for k in MODEL_KEYS
            if self.model_path(k).exists() and self._supports_taxonomy(k)
        ]

    def best_model_key(self) -> str | None:
        data = _read_json(self.settings.outputs_dir / "best_model.json") or {}
        return data.get("best_model_key") if data.get("best_model_key") in self.available_keys() else None

    def selected_key(self) -> str:
        avail = self.available_keys()
        for candidate in (self._selected, self.settings.default_model, self.best_model_key()):
            if candidate and candidate in avail:
                return candidate
        return avail[0] if avail else self.settings.default_model

    def select(self, key: str) -> str:
        if key not in MODEL_KEYS:
            raise AppError(400, "UNKNOWN_MODEL", f"Unknown model '{key}'. Choose one of: {', '.join(MODEL_KEYS)}.")
        if key not in self.available_keys():
            if self.model_path(key).is_file() and self.metadata(key) is not None:
                raise AppError(409, "MODEL_UNSUPPORTED", UNSUPPORTED_MODEL_MESSAGE)
            raise AppError(409, "MODEL_NOT_TRAINED", f"{MODEL_KEYS[key]} has not been trained yet. {MODEL_NOT_TRAINED_MESSAGE}")
        self._selected = key
        try:
            self.settings.state_file.write_text(json.dumps({"selected_model": key}), encoding="utf-8")
        except OSError:
            log.warning("Could not persist the selected model (state file not writable)")
        return key

    def tensorflow_version(self) -> str | None:
        for pkg in ("tensorflow", "tensorflow-cpu", "tensorflow-intel"):
            try:
                return importlib_metadata.version(pkg)
            except importlib_metadata.PackageNotFoundError:
                continue
        return None

    def info_list(self) -> list[dict]:
        selected, avail = self.selected_key(), self.available_keys()
        out = []
        for key, name in MODEL_KEYS.items():
            meta, metrics = (self.metadata(key) if key in avail else None), self.metrics(key)
            eff = (metrics or {}).get("efficiency", {})
            test = (metrics or {}).get("test") or {}
            out.append({
                "key": key, "name": name, "available": key in avail, "selected": key == selected,
                "parameters": (meta or {}).get("parameters", {}).get("total"), "size_mb": eff.get("size_mb"),
                "inference_ms": eff.get("inference_ms_mean"), "img_size": (meta or {}).get("img_size"),
                "trained_at": (meta or {}).get("trained_at"), "pretrained_weights": (meta or {}).get("pretrained"),
                "test_accuracy": test.get("accuracy"), "test_f1_macro": test.get("f1_macro"),
                "has_metrics": metrics is not None, "gradcam_layer": (meta or {}).get("gradcam_layer"),
            })
        return out

    # ---- loading -----------------------------------------------------------------------------
    def load(self, key: str) -> LoadedModel:
        if key not in MODEL_KEYS:
            raise AppError(400, "UNKNOWN_MODEL", f"Unknown model '{key}'. Choose one of: {', '.join(MODEL_KEYS)}.")
        if key in self._loaded:
            return self._loaded[key]
        if key not in self.available_keys():
            if self.model_path(key).is_file() and self.metadata(key) is not None:
                raise AppError(409, "MODEL_UNSUPPORTED", UNSUPPORTED_MODEL_MESSAGE)
            raise AppError(503, "MODEL_NOT_TRAINED", MODEL_NOT_TRAINED_MESSAGE)
        with self._load_lock:
            if key in self._loaded:
                return self._loaded[key]
            try:
                import keras
            except ImportError:
                raise AppError(503, "TENSORFLOW_MISSING",
                               "TensorFlow is not installed on the server, so models cannot be loaded.") from None
            meta = self.metadata(key) or {}
            try:
                model = keras.models.load_model(self.model_path(key), compile=False)
                if int(model.output_shape[-1]) != len(meta["class_names"]):
                    raise ValueError("model output size does not match metadata class list")
            except Exception:
                log.exception("Failed to load model '%s'", key)
                raise AppError(503, "MODEL_LOAD_FAILED",
                               "The model file could not be loaded. It may be corrupted or built with an incompatible "
                               "TensorFlow version. Please retrain the model.") from None
            loaded = LoadedModel(key=key, name=MODEL_KEYS[key], model=model, meta=meta)
            self._loaded[key] = loaded
            log.info("Loaded model %s (%s parameters)", key, f"{model.count_params():,}")
            return loaded

    def loaded_keys(self) -> list[str]:
        return list(self._loaded)
