"""ECG prediction endpoints — one-shot inference from raw signal."""

import time
import numpy as np
from fastapi import APIRouter, HTTPException

from services.api.schemas import ECGRequest, PredictionResponse
from services.pipeline.filtering import apply_bandpass_filter
from services.pipeline.preprocessing import normalize_signal, resample_signal, check_signal_quality
from services.pipeline.bpm_estimator import estimate_bpm, classify_heart_rate
from services.model.predictor import load_model, predict_signal, MODEL_SAMPLE_RATE, MODEL_INPUT_SAMPLES
from services.monitoring.metrics import (
    PREDICTIONS_TOTAL, PREDICTION_LATENCY, PREDICTION_CONFIDENCE,
    CURRENT_BPM, SIGNAL_QUALITY,
)

router = APIRouter(prefix="/ecg", tags=["ECG"])


@router.post("/predict", response_model=PredictionResponse)
def predict_ecg(data: ECGRequest):
    """Run the full pipeline on a raw ECG signal and return classification."""
    start = time.time()

    signal = np.array(data.signal)
    is_good, quality_msg, quality_score = check_signal_quality(signal)
    SIGNAL_QUALITY.set(quality_score)

    if not is_good:
        raise HTTPException(status_code=422, detail=f"Poor signal quality: {quality_msg}")

    resampled = resample_signal(signal, data.sampling_rate, MODEL_SAMPLE_RATE)
    filtered = apply_bandpass_filter(resampled, sampling_rate=MODEL_SAMPLE_RATE)
    normalized = normalize_signal(filtered)

    bpm_result = estimate_bpm(normalized, sampling_rate=MODEL_SAMPLE_RATE)
    if bpm_result["bpm"]:
        CURRENT_BPM.set(bpm_result["bpm"])

    if len(normalized) < MODEL_INPUT_SAMPLES:
        padded = np.zeros(MODEL_INPUT_SAMPLES)
        padded[:len(normalized)] = normalized
        normalized = padded
    elif len(normalized) > MODEL_INPUT_SAMPLES:
        normalized = normalized[:MODEL_INPUT_SAMPLES]

    model = load_model()
    result = predict_signal(model, normalized)

    latency = time.time() - start
    PREDICTION_LATENCY.observe(latency)
    PREDICTIONS_TOTAL.labels(class_name=result["class"]).inc()
    PREDICTION_CONFIDENCE.observe(result["confidence"])

    return PredictionResponse(
        prediction=result["class"],
        class_index=result["class_index"],
        confidence=result["confidence"],
        bpm=bpm_result["bpm"],
        bpm_confidence=bpm_result["confidence"],
        signal_quality=quality_msg,
        signal_quality_score=quality_score,
        probabilities=result["probabilities"],
    )
