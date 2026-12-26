"""Application errors -> consistent JSON: {"error": {"code": ..., "message": ...}}."""
from __future__ import annotations


class AppError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


MODEL_NOT_TRAINED_MESSAGE = "Model not trained yet. Please train the model first."
