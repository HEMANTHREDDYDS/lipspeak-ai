from typing import Any

from pydantic import BaseModel


class HealthResponse(BaseModel):

    status: str

    application: str

    api_version: str


class ReadinessResponse(BaseModel):

    status: str

    model_loaded: bool

    device: str | None = None


class PredictionResponse(BaseModel):

    prediction_id: str

    status: str

    created_at_utc: str

    transcript: str

    word_count: int

    grammar_valid: bool

    video: dict[str, Any]

    preprocessing: dict[str, Any]

    alternative_predictions: dict[str, str]

    word_predictions: list[dict[str, Any]]

    mean_selected_word_head_probability: float

    confidence_calibrated: bool

    model: dict[str, Any]

    timing_ms: dict[str, float]

    warnings: list[str]