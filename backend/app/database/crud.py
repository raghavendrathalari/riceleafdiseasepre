"""Create / read operations for prediction history. Only non-personal data is stored."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from app.database.database import Database


def _row(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["top_predictions"] = json.loads(d["top_predictions"])
    return d


def create_prediction(db: Database, *, filename: str, image_file: str | None, gradcam_file: str | None,
                      predicted_class: str, confidence: float, confidence_level: str,
                      top_predictions: list[dict], model_key: str, model_name: str) -> dict[str, Any]:
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with db.connect() as conn:
        cur = conn.execute(
            "INSERT INTO predictions (filename, image_file, gradcam_file, predicted_class, confidence, confidence_level,"
            " top_predictions, model_key, model_name, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (filename, image_file, gradcam_file, predicted_class, confidence, confidence_level,
             json.dumps(top_predictions), model_key, model_name, created))
        new_id = cur.lastrowid
    return {"id": new_id, "created_at": created}


def get_prediction(db: Database, prediction_id: int) -> dict[str, Any] | None:
    with db.connect() as conn:
        r = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    return _row(r) if r else None


def list_predictions(db: Database, limit: int = 20, offset: int = 0) -> tuple[int, list[dict[str, Any]]]:
    with db.connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return total, [_row(r) for r in rows]


def get_stats(db: Database) -> dict[str, Any]:
    with db.connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        by_class = {r[0]: r[1] for r in conn.execute(
            "SELECT predicted_class, COUNT(*) FROM predictions GROUP BY predicted_class ORDER BY COUNT(*) DESC")}
        by_model = {r[0]: r[1] for r in conn.execute(
            "SELECT model_name, COUNT(*) FROM predictions GROUP BY model_name ORDER BY COUNT(*) DESC")}
        avg = conn.execute("SELECT AVG(confidence) FROM predictions").fetchone()[0]
    most = next(iter(by_class), None)
    return {"total_predictions": total, "most_frequent_disease": most, "predictions_by_disease": by_class,
            "predictions_by_model": by_model, "average_confidence": round(avg, 2) if avg is not None else None}
