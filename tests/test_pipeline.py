"""Tests for the signal processing pipeline."""

import numpy as np
import pytest
from services.pipeline.filtering import apply_bandpass_filter, apply_notch_filter
from services.pipeline.preprocessing import normalize_signal, resample_signal, check_signal_quality
from services.pipeline.bpm_estimator import estimate_bpm, classify_heart_rate


def _make_sine_signal(freq=1.0, duration=10, fs=360):
    t = np.arange(0, duration, 1 / fs)
    return np.sin(2 * np.pi * freq * t)


def test_bandpass_filter_preserves_signal_length():
    signal = _make_sine_signal(freq=10, duration=5)
    filtered = apply_bandpass_filter(signal, sampling_rate=360)
    assert len(filtered) == len(signal)


def test_bandpass_removes_high_frequency():
    fs = 360
    t = np.arange(0, 5, 1 / fs)
    low_freq = np.sin(2 * np.pi * 5 * t)
    high_freq = np.sin(2 * np.pi * 100 * t)
    combined = low_freq + high_freq
    filtered = apply_bandpass_filter(combined, sampling_rate=fs, highcut=40)
    power_before = np.mean(high_freq ** 2)
    residual = filtered - low_freq
    power_after = np.mean(residual ** 2)
    assert power_after < power_before * 0.1


def test_normalize_signal_output_range():
    signal = np.random.randn(1000) * 100 + 500
    normalized = normalize_signal(signal)
    assert np.abs(np.mean(normalized)) < 1.0
    assert np.all(normalized >= -5)
    assert np.all(normalized <= 5)


def test_resample_signal():
    signal = np.random.randn(2500)
    resampled = resample_signal(signal, 250, 360)
    expected_len = int(2500 * 360 / 250)
    assert len(resampled) == expected_len


def test_resample_same_rate():
    signal = np.random.randn(1000)
    result = resample_signal(signal, 250, 250)
    np.testing.assert_array_equal(result, signal)


def test_check_signal_quality_good():
    signal = np.random.randn(500) * 10 + 500
    is_good, msg, score = check_signal_quality(signal)
    assert is_good
    assert msg == "OK"
    assert score > 0


def test_check_signal_quality_flat():
    signal = np.ones(500)
    is_good, msg, _ = check_signal_quality(signal)
    assert not is_good
    assert "flat" in msg.lower()


def test_classify_heart_rate():
    assert classify_heart_rate(50)["label"] == "Bradycardia"
    assert classify_heart_rate(75)["label"] == "Normal Sinus Rhythm"
    assert classify_heart_rate(120)["label"] == "Tachycardia"
    assert classify_heart_rate(None)["label"] == "Unknown"


def test_classify_severity():
    assert classify_heart_rate(35)["severity"] == "severe"
    assert classify_heart_rate(55)["severity"] == "mild"
    assert classify_heart_rate(160)["severity"] == "severe"
