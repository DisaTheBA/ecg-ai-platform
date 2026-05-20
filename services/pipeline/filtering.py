"""Bandpass and notch filtering for ECG signals."""

import numpy as np
import scipy.signal


def apply_bandpass_filter(
    signal: np.ndarray,
    sampling_rate: float = 360,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 3,
) -> np.ndarray:
    nyquist = 0.5 * sampling_rate
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = scipy.signal.butter(order, [low, high], btype="band")
    return scipy.signal.filtfilt(b, a, signal).astype(np.float64)


def apply_notch_filter(
    signal: np.ndarray,
    sampling_rate: float = 360,
    freq: float = 50.0,
    quality: float = 30.0,
) -> np.ndarray:
    """Remove powerline interference (50/60 Hz)."""
    b, a = scipy.signal.iirnotch(freq, quality, sampling_rate)
    return scipy.signal.filtfilt(b, a, signal).astype(np.float64)
