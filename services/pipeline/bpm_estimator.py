"""Heart rate (BPM) estimation from processed ECG signals."""

import numpy as np
import scipy.signal


def estimate_bpm(
    signal: np.ndarray,
    sampling_rate: float = 360,
    min_bpm: float = 30,
    max_bpm: float = 200,
) -> dict:
    """Estimate BPM via R-peak detection.

    Returns dict with bpm, r_peak_count, rr_intervals, and confidence.
    """
    min_distance = int(sampling_rate * 60 / max_bpm)
    signal_mean = np.mean(signal)
    signal_std = np.std(signal)

    peaks, properties = scipy.signal.find_peaks(
        signal,
        height=signal_mean + 0.3 * signal_std,
        distance=min_distance,
        prominence=0.3 * signal_std,
    )

    if len(peaks) < 2:
        return {"bpm": None, "r_peak_count": len(peaks), "rr_intervals": [], "confidence": 0.0}

    rr_intervals = np.diff(peaks) / sampling_rate
    rr_mean = np.mean(rr_intervals)
    rr_std = np.std(rr_intervals)

    valid_rr = rr_intervals[np.abs(rr_intervals - rr_mean) < 2 * rr_std]
    if len(valid_rr) == 0:
        valid_rr = rr_intervals

    avg_rr = np.mean(valid_rr)
    bpm = 60.0 / avg_rr

    rr_cv = rr_std / (rr_mean + 1e-6)
    confidence = max(0.0, min(1.0, 1.0 - rr_cv))

    if not (min_bpm <= bpm <= max_bpm):
        return {"bpm": None, "r_peak_count": len(peaks), "rr_intervals": rr_intervals.tolist(), "confidence": 0.0}

    return {
        "bpm": round(float(bpm), 1),
        "r_peak_count": len(peaks),
        "rr_intervals": valid_rr.tolist(),
        "confidence": round(float(confidence), 2),
    }


def classify_heart_rate(bpm: float | None) -> dict:
    """Classify BPM into clinical categories."""
    if bpm is None:
        return {"label": "Unknown", "class_index": -1, "severity": "unknown"}

    if bpm < 60:
        severity = "mild" if bpm >= 50 else "moderate" if bpm >= 40 else "severe"
        return {"label": "Bradycardia", "class_index": 0, "severity": severity}
    elif bpm <= 100:
        return {"label": "Normal Sinus Rhythm", "class_index": 1, "severity": "normal"}
    else:
        severity = "mild" if bpm <= 120 else "moderate" if bpm <= 150 else "severe"
        return {"label": "Tachycardia", "class_index": 2, "severity": severity}
