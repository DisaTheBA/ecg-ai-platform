"""ECG stream consumer — reads raw samples, runs pipeline + model, publishes results."""

import os
import json
import time
import logging
import numpy as np
import scipy.signal
import redis

from services.pipeline.filtering import apply_bandpass_filter
from services.pipeline.preprocessing import normalize_signal, resample_signal, check_signal_quality
from services.pipeline.bpm_estimator import estimate_bpm, classify_heart_rate
from services.model.predictor import load_model, predict_signal, MODEL_SAMPLE_RATE, MODEL_INPUT_SAMPLES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [CONSUMER] %(message)s")
logger = logging.getLogger(__name__)

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
SAMPLING_RATE = int(os.getenv("ECG_SAMPLING_RATE", "250"))

STREAM_RAW = "ecg:raw"
STREAM_PROCESSED = "ecg:processed"
LATEST_KEY = "ecg:latest"
HISTORY_KEY = "ecg:history"

WINDOW_SECONDS = 10
WINDOW_SAMPLES = SAMPLING_RATE * WINDOW_SECONDS
PROCESS_INTERVAL = 3.0
MAX_STREAM_LEN = 50_000
MAX_HISTORY = 500


def run_consumer():
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    r.ping()
    logger.info("Connected to Redis at %s:%s", REDIS_HOST, REDIS_PORT)

    model = load_model()
    logger.info("Model loaded successfully")

    r.set("ecg:consumer:status", "running")

    raw_buffer: list[float] = []
    last_id = "0-0"
    last_process_time = 0.0
    predictions_count = 0

    while True:
        entries = r.xread({STREAM_RAW: last_id}, count=500, block=1000)
        if not entries:
            continue

        for stream_name, messages in entries:
            for msg_id, data in messages:
                last_id = msg_id
                raw_buffer.append(float(data["value"]))

        if len(raw_buffer) > WINDOW_SAMPLES * 2:
            raw_buffer = raw_buffer[-WINDOW_SAMPLES:]

        now = time.time()
        if len(raw_buffer) >= WINDOW_SAMPLES and (now - last_process_time) >= PROCESS_INTERVAL:
            last_process_time = now
            window = np.array(raw_buffer[-WINDOW_SAMPLES:])

            is_good, quality_msg, quality_score = check_signal_quality(window)

            resampled = resample_signal(window, SAMPLING_RATE, MODEL_SAMPLE_RATE)
            filtered = apply_bandpass_filter(resampled, sampling_rate=MODEL_SAMPLE_RATE)
            normalized = normalize_signal(filtered)

            bpm_result = estimate_bpm(normalized, sampling_rate=MODEL_SAMPLE_RATE)
            hr_class = classify_heart_rate(bpm_result["bpm"])

            if len(normalized) == MODEL_INPUT_SAMPLES:
                model_result = predict_signal(model, normalized)
            else:
                padded = np.zeros(MODEL_INPUT_SAMPLES)
                padded[:len(normalized)] = normalized[:MODEL_INPUT_SAMPLES]
                model_result = predict_signal(model, padded)

            predictions_count += 1
            result = {
                "timestamp": now,
                "bpm": bpm_result["bpm"],
                "bpm_confidence": bpm_result["confidence"],
                "r_peak_count": bpm_result["r_peak_count"],
                "model_prediction": model_result["class"],
                "model_class_index": model_result["class_index"],
                "model_confidence": model_result["confidence"],
                "probabilities": json.dumps(model_result["probabilities"]),
                "hr_classification": hr_class["label"],
                "hr_severity": hr_class["severity"],
                "signal_quality": quality_msg,
                "signal_quality_score": quality_score,
                "signal_window": json.dumps(window[-250:].tolist()),
                "processed_window": json.dumps(normalized[-360:].tolist()),
            }

            r.xadd(STREAM_PROCESSED, {k: str(v) for k, v in result.items()}, maxlen=MAX_STREAM_LEN)
            r.set(LATEST_KEY, json.dumps(result))
            r.lpush(HISTORY_KEY, json.dumps(result))
            r.ltrim(HISTORY_KEY, 0, MAX_HISTORY - 1)

            r.set("ecg:consumer:predictions_count", predictions_count)
            r.set("ecg:consumer:last_prediction", model_result["class"])
            r.set("ecg:consumer:last_bpm", str(bpm_result["bpm"] or 0))

            logger.info(
                "Prediction #%d: %s | BPM=%.1f | Confidence=%.1f%% | Quality=%s",
                predictions_count,
                model_result["class"],
                bpm_result["bpm"] or 0,
                model_result["confidence"],
                quality_msg,
            )


if __name__ == "__main__":
    logger.info("Starting ECG consumer...")
    try:
        run_consumer()
    except KeyboardInterrupt:
        logger.info("Consumer stopped by user.")
    except Exception as e:
        logger.exception("Consumer error: %s", e)
