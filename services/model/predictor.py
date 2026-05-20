"""Model loading and inference for ECG BPM classification."""

import os
import numpy as np
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)

MODEL_SAMPLE_RATE = 360
WINDOW_SECONDS = 10
MODEL_INPUT_SAMPLES = MODEL_SAMPLE_RATE * WINDOW_SECONDS  # 3600

CLASS_NAMES = ["Bradycardia (<60 BPM)", "Normal (60-100 BPM)", "Tachycardia (>100 BPM)"]

_model_cache: tf.keras.Model | None = None


def load_model(model_path: str | None = None) -> tf.keras.Model:
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    path = model_path or os.getenv("MODEL_PATH", "model/ecg_bpm_classifier.h5")
    logger.info("Loading ECG model from %s", path)
    _model_cache = tf.keras.models.load_model(path)
    logger.info("Model loaded — input shape: %s", _model_cache.input_shape)
    return _model_cache


def predict_signal(
    model: tf.keras.Model,
    signal: np.ndarray,
) -> dict:
    """Run inference on a pre-processed, normalised signal.

    Expects signal of length MODEL_INPUT_SAMPLES (3600).
    """
    if len(signal) != MODEL_INPUT_SAMPLES:
        raise ValueError(f"Expected {MODEL_INPUT_SAMPLES} samples, got {len(signal)}")

    model_input = signal.reshape(1, MODEL_INPUT_SAMPLES, 1)
    probabilities = model.predict(model_input, verbose=0)[0]
    predicted_class = int(np.argmax(probabilities))

    return {
        "class_index": predicted_class,
        "class": CLASS_NAMES[predicted_class],
        "confidence": round(float(probabilities[predicted_class]) * 100, 1),
        "probabilities": {
            CLASS_NAMES[i]: round(float(p) * 100, 1)
            for i, p in enumerate(probabilities)
        },
    }
