from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends

from app.deps import Services, get_services
from app.models.schemas import ClassesResponse, HealthResponse
from app.utils.errors import MODEL_NOT_TRAINED_MESSAGE

router = APIRouter(tags=["System"])

DEFAULT_CLASSES = ["bacterial_leaf_blight", "blast", "brown_spot", "healthy", "leaf_smut", "sheath_blight", "tungro"]


@router.get("/", summary="API overview")
def root(services: Services = Depends(get_services)):
    s = services.settings
    ready = bool(services.models.available_keys())
    return {
        "name": s.app_name, "version": s.app_version, "docs": "/docs", "redoc": "/redoc", "health": "/health",
        "model_ready": ready, "message": None if ready else MODEL_NOT_TRAINED_MESSAGE,
        "endpoints": ["/health", "/classes", "/predict", "/predict/explain", "/disease/{disease_name}", "/models",
                      "/model-comparison", "/history", "/history/{id}", "/stats"],
        "note": "General educational tool - not a professional agricultural diagnosis.",
    }


@router.get("/health", response_model=HealthResponse, summary="Liveness and model/database status")
def health(services: Services = Depends(get_services)):
    avail = services.models.available_keys()
    gate_dir = services.settings.saved_models_dir / "rice_leaf_gate"
    gate_ready = (gate_dir / "model.keras").is_file() and (gate_dir / "metadata.json").is_file()
    model_ready = bool(avail)
    prediction_ready = model_ready and (not services.settings.rice_gate_enabled or gate_ready)
    if not model_ready:
        message = MODEL_NOT_TRAINED_MESSAGE
    elif services.settings.rice_gate_enabled and not gate_ready:
        message = "Rice-image verifier not trained yet. Please train the image verifier before analyzing photos."
    else:
        message = None
    return {"status": "ok", "version": services.settings.app_version,
            "database": "ok" if services.db.available else "unavailable",
            "tensorflow": services.models.tensorflow_version(), "models_available": avail,
            "loaded_models": services.models.loaded_keys(), "selected_model": services.models.selected_key(),
            "model_ready": model_ready, "rice_gate_ready": gate_ready,
            "prediction_ready": prediction_ready, "message": message}


@router.get("/classes", response_model=ClassesResponse, summary="Classes known to a trained model")
def classes(model_key: Literal["litecnn", "mobilenetv3", "efficientnetb0"] | None = None,
            services: Services = Depends(get_services)):
    key = model_key or services.models.selected_key()
    meta = services.models.metadata(key) if key in services.models.available_keys() else None
    keys = meta["class_names"] if meta else DEFAULT_CLASSES
    return {"trained": meta is not None, "model": meta["model_name"] if meta else None,
            "classes": [{"key": k, "name": services.diseases.display_name(k)} for k in keys],
            "message": None if meta else f"{MODEL_NOT_TRAINED_MESSAGE} Showing the default seven-class field taxonomy."}
