"""Dashboard statistics (derived from the prediction history)."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_selected_model_key
from app.api.routes_history import history_item
from app.config import MODEL_REGISTRY
from app.database import crud
from app.database.database import get_db
from app.models.schemas import DashboardStats
from app.services.model_service import get_model_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard/stats", response_model=DashboardStats, summary="Usage statistics for the dashboard")
def dashboard_stats(db: Session = Depends(get_db)):
    ms = get_model_service()
    selected = get_selected_model_key(db, ms)
    base = {"selected_model": selected, "selected_model_name": MODEL_REGISTRY[selected]["display_name"]}
    try:
        s = crud.stats(db)
        _, recent = crud.list_predictions(db, 5, 0)
    except Exception:  # noqa: BLE001 - dashboard still renders when the DB is down
        logger.warning("Dashboard statistics unavailable", exc_info=True)
        return {**base, "total_predictions": 0, "predictions_by_disease": {}, "predictions_by_model": {},
                "database_available": False}
    return {
        **base,
        "total_predictions": s["total"],
        "most_frequent_disease": s["most_frequent"],
        "predictions_by_disease": s["by_disease"],
        "predictions_by_model": s["by_model"],
        "average_confidence": s["average_confidence"],
        "recent": [history_item(r) for r in recent],
        "database_available": True,
    }
