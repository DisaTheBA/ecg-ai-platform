"""Pydantic schemas for the ECG API."""

from pydantic import BaseModel, Field


class ECGRequest(BaseModel):
    signal: list[float] = Field(..., min_length=100, description="Raw ECG ADC values (0-1023)")
    sampling_rate: int = Field(default=250, ge=100, le=1000)


class PredictionResponse(BaseModel):
    prediction: str
    class_index: int
    confidence: float
    bpm: float | None
    bpm_confidence: float
    signal_quality: str
    signal_quality_score: float
    probabilities: dict[str, float]


class StreamStatus(BaseModel):
    producer_status: str
    consumer_status: str
    total_samples_produced: int
    predictions_count: int
    last_prediction: str
    last_bpm: float
    last_scenario: str


class LatestReading(BaseModel):
    timestamp: float
    bpm: float | None
    bpm_confidence: float
    model_prediction: str
    model_confidence: float
    hr_classification: str
    hr_severity: str
    signal_quality: str
    signal_quality_score: float
    probabilities: dict[str, float]
    signal_window: list[float]
    processed_window: list[float]


class ExplainRequest(BaseModel):
    prediction: str
    bpm: float | None = None
    confidence: float = 0.0
    patient_context: str = ""


class ExplainResponse(BaseModel):
    explanation: str
    clinical_context: str
    sources: list[str]
    recommendations: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    redis_connected: bool
    version: str
