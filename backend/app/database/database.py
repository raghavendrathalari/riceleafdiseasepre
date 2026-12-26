"""SQLite access (standard library). Tables are created automatically on start-up."""
from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    filename          TEXT    NOT NULL,
    image_file        TEXT,
    gradcam_file      TEXT,
    predicted_class   TEXT    NOT NULL,
    confidence        REAL    NOT NULL,
    confidence_level  TEXT    NOT NULL,
    top_predictions   TEXT    NOT NULL,
    model_key         TEXT    NOT NULL,
    model_name        TEXT    NOT NULL,
    created_at        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (created_at DESC);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.available = False

    def init(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.connect() as conn:
                conn.executescript(SCHEMA)
            self.available = True
            log.info("Database ready at %s", self.path)
        except (sqlite3.Error, OSError) as exc:
            self.available = False
            log.error("Database unavailable (%s). Prediction history is disabled.", exc)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
