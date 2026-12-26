"""Application-specific exceptions. Each one carries a user-friendly message and an HTTP status code."""
from __future__ import annotations

from app.config import MODEL_NOT_TRAINED_MESSAGE


class AppError(Exception):
    status_code = 500
    code = "INTERNAL_ERROR"

    def __init__(self, message: str, *, status_code: int | None = None, code: str | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class InvalidImageError(AppError):
    status_code = 400
    code = "INVALID_IMAGE"


class UnsupportedMediaError(AppError):
    status_code = 415
    code = "UNSUPPORTED_FILE_TYPE"


class FileTooLargeError(AppError):
    status_code = 413
    code = "FILE_TOO_LARGE"


class ModelNotTrainedError(AppError):
    status_code = 503
    code = "MODEL_NOT_TRAINED"

    def __init__(self, message: str = MODEL_NOT_TRAINED_MESSAGE):
        super().__init__(message)


class TensorFlowUnavailableError(AppError):
    status_code = 503
    code = "TENSORFLOW_UNAVAILABLE"

    def __init__(self):
        super().__init__(
            "TensorFlow is not installed in the backend environment, so models cannot be loaded. "
            "Use Python 3.11 and run: pip install -r backend/requirements.txt"
        )


class ModelLoadError(AppError):
    status_code = 500
    code = "MODEL_LOAD_FAILED"

    def __init__(self, message: str = "The trained model file could not be loaded. Please re-train or re-install the model."):
        super().__init__(message)


class PredictionError(AppError):
    status_code = 500
    code = "PREDICTION_FAILED"

    def __init__(self, message: str = "Prediction failed. Please try again with a different image."):
        super().__init__(message)


class NotFoundError(AppError):
    status_code = 404
    code = "NOT_FOUND"


class BadRequestError(AppError):
    status_code = 400
    code = "BAD_REQUEST"


class DatabaseUnavailableError(AppError):
    status_code = 503
    code = "DATABASE_UNAVAILABLE"

    def __init__(self, message: str = "The history database is currently unavailable. Please try again later."):
        super().__init__(message)
