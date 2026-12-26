from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from app.database import crud
from app.deps import Services, get_services
from app.models.schemas import ErrorResponse, HistoryList, PredictionResponse, StatsResponse
from app.utils.errors import AppError

log = logging.getLogger(__name__)
router = APIRouter(tags=["History"])


def _require_db(services: Services) -> None:
    if not services.db.available:
        raise AppError(503, "DATABASE_UNAVAILABLE", "Prediction history is temporarily unavailable.")


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except AppError:
        raise
    except Exception:
        log.exception("Database error")
        raise AppError(503, "DATABASE_UNAVAILABLE", "Prediction history is temporarily unavailable.") from None


@router.get("/history", response_model=HistoryList, summary="Recent predictions (newest first)",
            responses={503: {"model": ErrorResponse}})
def list_history(limit: Annotated[int, Query(ge=1, le=100)] = 20, offset: Annotated[int, Query(ge=0)] = 0,
                 services: Services = Depends(get_services)):
    _require_db(services)
    total, rows = _guard(crud.list_predictions, services.db, limit, offset)
    return {"total": total, "limit": limit, "offset": offset,
            "items": [services.predictions.history_item(r) for r in rows]}


@router.get("/history/{prediction_id}", response_model=PredictionResponse, summary="One stored prediction",
            responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
def get_history_item(prediction_id: Annotated[int, Path(ge=1)], services: Services = Depends(get_services)):
    _require_db(services)
    rec = _guard(crud.get_prediction, services.db, prediction_id)
    if rec is None:
        raise AppError(404, "NOT_FOUND", f"Prediction {prediction_id} was not found.")
    return services.predictions.history_detail(rec)


@router.get("/stats", response_model=StatsResponse, summary="Aggregate prediction statistics for the dashboard",
            responses={503: {"model": ErrorResponse}})
def stats(services: Services = Depends(get_services)):
    _require_db(services)
    return _guard(crud.get_stats, services.db)
