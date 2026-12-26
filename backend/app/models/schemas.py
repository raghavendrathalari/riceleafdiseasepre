"""Pydantic request / response models (these also drive the Swagger documentation)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TopPrediction(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    class_name: str = Field(alias="class", description="Display name of the class", examples=["Blast"])
    key: str = Field(description="Machine-friendly class key", examples=["blast"])
    confidence: float = Field(description="Probability in percent (0-100)", examples=[94.32])


class DiseaseInfo(BaseModel):
    key: str
    name: str
    cause_type: str
    causal_agent: str
    description: str
    symptoms: list[str]
    leaf_characteristics: list[str]
    favorable_conditions: list[str]
    prevention: list[str]
    management: list[str]
    disclaimer: str


class PredictionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True, protected_namespaces=())
    id: int | None = Field(None, description="History id (null when the database is unavailable)")
    filename: str
    predicted_class: str = Field(examples=["Blast"])
    predicted_class_key: str = Field(examples=["blast"])
    confidence: float = Field(description="Confidence of the top prediction in percent", examples=[94.32])
    confidence_level: Literal["high", "moderate", "low"]
    confidence_message: str
    top_predictions: list[TopPrediction]
    model: str = Field(description="Display name of the model that produced the result", examples=["RiceLeaf-LiteCNN"])
    model_key: str
    gradcam_available: bool
    gradcam_image_base64: str | None = Field(None, description="Grad-CAM overlay as a data URI (PNG/JPEG)")
    gradcam_image_url: str | None = None
    original_image_url: str | None = None
    explanation: str | None = None
    warnings: list[str] = []
    disease_info: DiseaseInfo | None = None
    inference_time_ms: float | None = None
    history_saved: bool = False
    created_at: str | None = None
    disclaimer: str


class HistoryItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    id: int
    filename: str
    predicted_class: str
    predicted_class_key: str
    confidence: float
    confidence_level: str
    model: str
    model_key: str
    created_at: str
    original_image_url: str | None = None


class HistoryList(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItem]


class StatsResponse(BaseModel):
    total_predictions: int
    most_frequent_disease: str | None
    predictions_by_disease: dict[str, int]
    predictions_by_model: dict[str, int]
    average_confidence: float | None


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    key: str
    name: str
    available: bool = Field(description="True when a trained model file exists")
    selected: bool
    parameters: int | None = None
    size_mb: float | None = None
    inference_ms: float | None = None
    img_size: int | None = None
    trained_at: str | None = None
    pretrained_weights: bool | None = None
    test_accuracy: float | None = None
    test_f1_macro: float | None = None
    has_metrics: bool = False
    gradcam_layer: str | None = None


class ModelsResponse(BaseModel):
    selected_model: str
    models: list[ModelInfo]
    message: str | None = None


class SelectModelRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_key: Literal["litecnn", "mobilenetv3", "efficientnetb0"]


class ComparisonResponse(BaseModel):
    available: bool
    message: str | None = None
    metric: str | None = None
    best_model_key: str | None = None
    best_model_name: str | None = None
    generated_at: str | None = None
    models: list[dict[str, Any]] = []
    note: str | None = None


class ClassItem(BaseModel):
    key: str
    name: str


class ClassesResponse(BaseModel):
    trained: bool
    model: str | None
    classes: list[ClassItem]
    message: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
    tensorflow: str | None
    models_available: list[str]
    loaded_models: list[str]
    selected_model: str
    model_ready: bool
    rice_gate_ready: bool
    prediction_ready: bool
    message: str | None = None


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
