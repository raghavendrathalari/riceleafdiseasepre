"""FastAPI application factory.

Run (from the backend/ folder):   uvicorn app.main:app --reload --port 8000
Swagger UI:                       http://localhost:8000/docs
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import routes_disease, routes_history, routes_models, routes_prediction, routes_system
from app.config import Settings, get_settings
from app.database.database import Database
from app.deps import Services
from app.services.disease_service import DiseaseService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService
from app.utils.errors import AppError
from app.utils.logging_config import setup_logging

log = logging.getLogger("app")

DESCRIPTION = """
AI-powered **rice leaf disease classification** with **explainable results (Grad-CAM)**.

* Classes (default): Bacterial Leaf Blight, Blast, Brown Spot, Sheath Blight, Tungro
* Models: RiceLeaf-LiteCNN, MobileNetV3, EfficientNetB0
* Educational tool only - **not** a professional agricultural diagnosis.
"""


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    for folder in (settings.uploads_dir / "images", settings.uploads_dir / "gradcam", settings.outputs_dir,
                   settings.saved_models_dir):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            log.warning("Could not create %s", folder)

    app = FastAPI(title=settings.app_name, version=settings.app_version, description=DESCRIPTION)

    db = Database(settings.database_path)
    db.init()
    models = ModelService(settings)
    diseases = DiseaseService()
    app.state.services = Services(settings, db, models, diseases, PredictionService(settings, models, db, diseases))
    if not models.available_keys():
        log.warning("No trained model found in %s - the API runs in 'model not trained' mode", settings.saved_models_dir)

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=False,
                       allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])

    # ---- error handling: friendly JSON, never a stack trace
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        fields = ", ".join(sorted({str(e["loc"][-1]) for e in exc.errors() if e.get("loc")})) or "request"
        return _error(422, "VALIDATION_ERROR", f"Invalid or missing input: {fields}.")

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        text = {404: "The requested resource was not found.", 405: "This method is not allowed for this endpoint."}
        return _error(exc.status_code, f"HTTP_{exc.status_code}", text.get(exc.status_code, str(exc.detail)))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return _error(500, "INTERNAL_ERROR", "Something went wrong on the server. Please try again.")

    for r in (routes_system, routes_prediction, routes_disease, routes_models, routes_history):
        app.include_router(r.router)

    app.mount("/media", StaticFiles(directory=settings.uploads_dir), name="media")
    app.mount("/artifacts", StaticFiles(directory=settings.outputs_dir), name="artifacts")
    return app


app = create_app()
