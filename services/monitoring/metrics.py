"""Prometheus metrics for the ECG platform."""

from prometheus_client import Counter, Histogram, Gauge, Info

PREDICTIONS_TOTAL = Counter(
    "ecg_predictions_total",
    "Total ECG predictions made",
    ["class_name"],
)

PREDICTION_LATENCY = Histogram(
    "ecg_prediction_latency_seconds",
    "Time taken for model inference",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

PREDICTION_CONFIDENCE = Histogram(
    "ecg_prediction_confidence",
    "Model prediction confidence distribution",
    buckets=[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 100],
)

CURRENT_BPM = Gauge(
    "ecg_current_bpm",
    "Current estimated heart rate",
)

SIGNAL_QUALITY = Gauge(
    "ecg_signal_quality_score",
    "Current signal quality score (0-1)",
)

STREAM_BUFFER_SIZE = Gauge(
    "ecg_stream_buffer_size",
    "Number of samples in the processing buffer",
)

MODEL_INFO = Info(
    "ecg_model",
    "Information about the loaded ECG model",
)
