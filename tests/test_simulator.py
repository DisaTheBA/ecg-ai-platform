"""Tests for the ECG simulator."""

import numpy as np
import pytest
from services.simulator.ecg_simulator import (
    generate_ecg_signal,
    generate_beat,
    ECGParams,
    NORMAL_PARAMS,
)


def test_generate_beat_shape():
    beat = generate_beat(NORMAL_PARAMS, num_samples=360)
    assert beat.shape == (360,)
    assert np.max(beat) > 0.5  # R-peak should be prominent


def test_generate_ecg_signal_length():
    signal, meta = generate_ecg_signal(duration_sec=10, sampling_rate=250)
    assert len(signal) == 2500
    assert meta["sampling_rate"] == 250
    assert meta["duration_sec"] == 10


def test_generate_ecg_signal_adc_range():
    signal, _ = generate_ecg_signal(duration_sec=5, sampling_rate=250, heart_rate=72)
    assert np.all(signal >= 0)
    assert np.all(signal <= 1023)


def test_different_heart_rates():
    for hr in [45, 72, 130]:
        signal, meta = generate_ecg_signal(duration_sec=10, sampling_rate=250, heart_rate=hr)
        assert len(signal) == 2500
        assert meta["heart_rate"] == hr


def test_noise_level():
    clean, _ = generate_ecg_signal(duration_sec=5, sampling_rate=250, noise_level=0)
    noisy, _ = generate_ecg_signal(duration_sec=5, sampling_rate=250, noise_level=0.1)
    assert np.std(noisy) != np.std(clean)
