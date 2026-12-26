from __future__ import annotations

import json

from fastapi import APIRouter, Depends

from app.config import MODEL_KEYS
from app.deps import Services, get_services
from app.models.schemas import ComparisonResponse, ErrorResponse, ModelsResponse, SelectModelRequest
from app.utils.errors import MODEL_NOT_TRAINED_MESSAGE, AppError

router = APIRouter(tags=["Models"])


@router.get("/models", response_model=ModelsResponse, summary="Available models and the selected one")
def list_models(services: Services = Depends(get_services)):
    models = services.models.info_list()
    message = None if any(m["available"] for m in models) else MODEL_NOT_TRAINED_MESSAGE
    return {"selected_model": services.models.selected_key(), "models": models, "message": message}


@router.post("/models/select", response_model=ModelsResponse, responses={409: {"model": ErrorResponse}},
             summary="Select the model used for predictions (admin)")
def select_model(body: SelectModelRequest, services: Services = Depends(get_services)):
    services.models.select(body.model_key)
    return list_models(services)


@router.get("/models/{model_key}/metrics", summary="Full evaluation metrics of one model (from real evaluation)",
            responses={404: {"model": ErrorResponse}})
def model_metrics(model_key: str, services: Services = Depends(get_services)):
    if model_key not in MODEL_KEYS:
        raise AppError(404, "UNKNOWN_MODEL", f"Unknown model '{model_key[:40]}'.")
    metrics = services.models.metrics(model_key)
    if metrics is None:
        raise AppError(404, "METRICS_NOT_FOUND",
                       f"No evaluation results for {MODEL_KEYS[model_key]} yet. Train and evaluate it first "
                       f"(python -m ml.evaluate --model {model_key}).")
    base = f"/artifacts/{model_key}"
    outputs = services.settings.outputs_dir / model_key
    metrics["artifacts"] = {name: f"{base}/{name}" for name in
                            ("confusion_matrix.png", "training_curves.png", "per_class_metrics.png")
                            if (outputs / name).exists()}
    return metrics


@router.get("/model-comparison", response_model=ComparisonResponse,
            summary="Accuracy / precision / recall / F1 / size / speed of every trained model")
def model_comparison(services: Services = Depends(get_services)):
    path = services.settings.outputs_dir / "model_comparison.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False, "message": "No model comparison available yet. Train and evaluate the models, "
                                                "then run: python -m ml.compare_models"}
    return {"available": True, "metric": data.get("metric"), "best_model_key": data.get("best_model_key"),
            "best_model_name": data.get("best_model_name"), "generated_at": data.get("generated_at"),
            "models": data.get("models", []), "note": data.get("note")}
