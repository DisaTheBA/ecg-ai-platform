"""Signal normalization and quality checks for ECG data."""

import numpy as np
import scipy.signal


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Z-score normalization with percentile-based outlier clipping."""
    p5, p95 = np.percentile(signal, [5, 95])
    clipped = np.clip(signal, p5, p95)
    mean = np.mean(clipped)
    std = np.std(clipped)
    if std < 0.01:
        return signal - mean
    normalized = (clipped - mean) / std
    return np.clip(normalized, -5, 5)


def resample_signal(
    signal: np.ndarray,
    original_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Resample signal from original_rate to target_rate."""
    if original_rate == target_rate:
        return signal
    num_target = int(len(signal) * target_rate / original_rate)
    return scipy.signal.resample(signal, num_target)


def check_signal_quality(signal: np.ndarray) -> tuple[bool, str, float]:
    """Returns (is_good, message, quality_score 0-1)."""
    if len(signal) < 100:
        return False, "Insufficient data", 0.0

    std = np.std(signal)
    if std < 0.01:
        return False, "Signal too flat - check electrodes", 0.1

    signal_range = np.max(signal) - np.min(signal)
    if signal_range < 0.1:
        return False, "Signal saturated", 0.1

    cv = std / (np.abs(np.mean(signal)) + 1e-6)
    if cv > 10:
        return False, "Excessive noise detected", 0.2

    snr = signal_range / (std + 1e-6)
    quality_score = min(1.0, snr / 20.0)
    return True, "OK", round(quality_score, 2)
