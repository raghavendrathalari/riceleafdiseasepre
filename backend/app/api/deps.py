"""Shared helpers for the route modules."""
from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.orm import Session

from app.database import crud
from app.services.model_service import ModelService

logger = logging.getLogger(__name__)


def get_selected_model_key(db: Optional[Session], ms: ModelService) -> str:
    """The model used for predictions: the admin's choice (stored in the DB) or an automatic default."""
    stored = None
    if db is not None:
        try:
            stored = crud.get_setting(db, crud.SELECTED_MODEL_KEY)
        except Exception:  # noqa: BLE001 - database problems must never block predictions
            logger.warning("Could not read the selected model from the database", exc_info=True)
    return ms.effective_selected_key(stored)
