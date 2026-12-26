"""Application settings (environment variables / .env file). Nothing sensitive is hard-coded."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]  # .../backend

MODEL_KEYS = {
    "litecnn": "RiceLeaf-LiteCNN",
    "mobilenetv3": "MobileNetV3",
    "efficientnetb0": "EfficientNetB0",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Rice Leaf Disease Detection API"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    log_dir: Path = BASE_DIR / "logs"

    # CORS: comma-separated list of allowed frontend origins
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    # Uploads / validation
    max_upload_mb: float = 8.0
    min_image_side: int = 64            # below this the image is rejected as unusable
    recommended_image_side: int = 224   # below this a quality warning is returned
    max_image_pixels: int = 50_000_000
    store_uploads: bool = True          # keep a (metadata-stripped) copy so History can show images

    # Paths
    saved_models_dir: Path = BASE_DIR / "saved_models"
    outputs_dir: Path = BASE_DIR / "outputs"
    uploads_dir: Path = BASE_DIR / "uploads"
    database_path: Path = BASE_DIR / "predictions.db"
    state_file: Path = BASE_DIR / "app_state.json"

    # Models / confidence
    default_model: str = "mobilenetv3"
    confidence_high: float = 0.85       # >= high  -> "High-confidence prediction"
    confidence_medium: float = 0.60     # >= medium -> "Moderate-confidence prediction", else low
    close_margin: float = 0.10          # if top1 - top2 < this, flag as uncertain between top-2
    enable_gradcam: bool = True
    rice_gate_enabled: bool = True

    @field_validator("saved_models_dir", "outputs_dir", "uploads_dir", "database_path", "state_file", "log_dir")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else (BASE_DIR / v).resolve()

    @field_validator("default_model")
    @classmethod
    def _known_model(cls, v: str) -> str:
        v = v.lower()
        if v not in MODEL_KEYS:
            raise ValueError(f"DEFAULT_MODEL must be one of {list(MODEL_KEYS)}")
        return v

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
