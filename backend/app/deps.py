"""Service container + FastAPI dependency."""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.config import Settings
from app.database.database import Database
from app.services.disease_service import DiseaseService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService


@dataclass
class Services:
    settings: Settings
    db: Database
    models: ModelService
    diseases: DiseaseService
    predictions: PredictionService


def get_services(request: Request) -> Services:
    return request.app.state.services
