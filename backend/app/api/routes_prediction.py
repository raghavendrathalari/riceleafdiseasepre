from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.deps import Services, get_services
from app.models.schemas import ErrorResponse, PredictionResponse

router = APIRouter(tags=["Prediction"])

_ERRORS = {
    400: {"model": ErrorResponse, "description": "Invalid or corrupted image"},
    413: {"model": ErrorResponse, "description": "File too large"},
    415: {"model": ErrorResponse, "description": "Unsupported file type"},
    422: {"model": ErrorResponse, "description": "Image quality too low / validation error"},
    503: {"model": ErrorResponse, "description": "Model or rice-image verifier not trained yet or could not be loaded"},
}


@router.post("/predict", response_model=PredictionResponse, responses=_ERRORS,
             summary="Classify a rice leaf image (no Grad-CAM)")
def predict(file: Annotated[UploadFile, File(description="Rice leaf image (JPG, PNG, BMP or WEBP)")],
            model: Annotated[str | None, Form(description="litecnn | mobilenetv3 | efficientnetb0 (default: selected model)")] = None,
            services: Services = Depends(get_services)):
    return services.predictions.predict(file, model, explain=False)


@router.post("/predict/explain", response_model=PredictionResponse, responses=_ERRORS,
             summary="Classify a rice leaf image and return the Grad-CAM explanation")
def predict_explain(file: Annotated[UploadFile, File(description="Rice leaf image (JPG, PNG, BMP or WEBP)")],
                    model: Annotated[str | None, Form(description="litecnn | mobilenetv3 | efficientnetb0 (default: selected model)")] = None,
                    services: Services = Depends(get_services)):
    return services.predictions.predict(file, model, explain=True)
