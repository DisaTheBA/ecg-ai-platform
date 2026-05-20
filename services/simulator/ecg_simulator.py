"""
Synthetic ECG generator using sum-of-Gaussians model (McSharry et al., 2003).
Produces realistic PQRST waveforms at configurable heart rates with optional noise.
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import Generator


@dataclass
class ECGParams:
    """PQRST morphology parameters: (amplitude, center_angle_deg, width)."""
    P: tuple = (0.25, -60, 25)
    Q: tuple = (-0.10, -15, 8)
    R: tuple = (1.00, 0, 10)
    S: tuple = (-0.30, 15, 8)
    T: tuple = (0.35, 90, 36)


BRADYCARDIA_PARAMS = ECGParams(P=(0.20, -65, 28), T=(0.30, 95, 40))
NORMAL_PARAMS = ECGParams()
TACHYCARDIA_PARAMS = ECGParams(P=(0.28, -55, 20), T=(0.40, 80, 30))

SCENARIO_PROFILES = {
    "bradycardia": {"hr_range": (40, 58), "params": BRADYCARDIA_PARAMS},
    "normal": {"hr_range": (62, 95), "params": NORMAL_PARAMS},
    "tachycardia": {"hr_range": (105, 150), "params": TACHYCARDIA_PARAMS},
    "variable": {"hr_range": (50, 130), "params": NORMAL_PARAMS},
}


def _gaussian(angle: np.ndarray, a: float, b_deg: float, w_deg: float) -> np.ndarray:
    b = np.radians(b_deg)
    w = np.radians(w_deg)
    delta = np.mod(angle - b + np.pi, 2 * np.pi) - np.pi
    return a * np.exp(-(delta ** 2) / (2 * w ** 2))


def generate_beat(params: ECGParams, num_samples: int = 360) -> np.ndarray:
    theta = np.linspace(-np.pi, np.pi, num_samples, endpoint=False)
    beat = np.zeros(num_samples)
    for component in [params.P, params.Q, params.R, params.S, params.T]:
        beat += _gaussian(theta, *component)
    return beat


def generate_ecg_signal(
    duration_sec: float,
    sampling_rate: int = 250,
    heart_rate: float = 72.0,
    noise_level: float = 0.05,
    params: ECGParams | None = None,
    baseline_wander: bool = True,
) -> tuple[np.ndarray, dict]:
    """Generate a synthetic ECG signal.

    Returns (signal, metadata) where signal values are in the 0-1023
    ADC range to match the Arduino hardware output.
    """
    params = params or NORMAL_PARAMS
    total_samples = int(duration_sec * sampling_rate)
    samples_per_beat = int(60.0 / heart_rate * sampling_rate)
    beat = generate_beat(params, samples_per_beat)

    num_beats = (total_samples // samples_per_beat) + 2
    raw = np.tile(beat, num_beats)[:total_samples]

    if baseline_wander:
        t = np.arange(total_samples) / sampling_rate
        wander = 0.05 * np.sin(2 * np.pi * 0.15 * t) + 0.03 * np.sin(2 * np.pi * 0.3 * t)
        raw += wander

    if noise_level > 0:
        raw += np.random.normal(0, noise_level, total_samples)

    signal_min, signal_max = raw.min(), raw.max()
    adc_signal = ((raw - signal_min) / (signal_max - signal_min) * 900 + 60).astype(np.float64)
    adc_signal = np.clip(adc_signal, 0, 1023)

    metadata = {
        "sampling_rate": sampling_rate,
        "heart_rate": heart_rate,
        "duration_sec": duration_sec,
        "total_samples": total_samples,
        "noise_level": noise_level,
    }
    return adc_signal, metadata


def ecg_stream(
    sampling_rate: int = 250,
    scenario: str = "variable",
    noise_level: float = 0.05,
) -> Generator[dict, None, None]:
    """Infinite generator yielding one ECG sample at a time with realistic timing.

    Cycles through heart-rate scenarios to showcase all three classification classes.
    """
    profile = SCENARIO_PROFILES.get(scenario, SCENARIO_PROFILES["variable"])
    hr_low, hr_high = profile["hr_range"]
    params = profile["params"]

    sample_interval = 1.0 / sampling_rate
    sample_index = 0

    while True:
        heart_rate = np.random.uniform(hr_low, hr_high)
        chunk_duration = np.random.uniform(8, 15)
        signal, meta = generate_ecg_signal(
            duration_sec=chunk_duration,
            sampling_rate=sampling_rate,
            heart_rate=heart_rate,
            noise_level=noise_level,
            params=params,
        )

        for value in signal:
            yield {
                "value": float(value),
                "timestamp": time.time(),
                "index": sample_index,
                "heart_rate_true": heart_rate,
            }
            sample_index += 1
            time.sleep(sample_interval)


def ecg_batch_stream(
    sampling_rate: int = 250,
    batch_size: int = 50,
    cycle_scenarios: bool = True,
    noise_level: float = 0.05,
) -> Generator[list[dict], None, None]:
    """Yields batches of ECG samples for more efficient streaming.

    When cycle_scenarios is True, rotates through bradycardia, normal,
    and tachycardia every 30-45 seconds to demo all classes.
    """
    scenarios = ["normal", "bradycardia", "normal", "tachycardia"]
    scenario_idx = 0
    sample_index = 0

    while True:
        scenario = scenarios[scenario_idx % len(scenarios)] if cycle_scenarios else "normal"
        profile = SCENARIO_PROFILES[scenario]
        hr_low, hr_high = profile["hr_range"]
        params = profile["params"]

        heart_rate = np.random.uniform(hr_low, hr_high)
        chunk_duration = np.random.uniform(30, 45)
        signal, _ = generate_ecg_signal(
            duration_sec=chunk_duration,
            sampling_rate=sampling_rate,
            heart_rate=heart_rate,
            noise_level=noise_level,
            params=params,
        )

        batch: list[dict] = []
        for value in signal:
            batch.append({
                "value": float(value),
                "timestamp": time.time(),
                "index": sample_index,
                "heart_rate_true": heart_rate,
                "scenario": scenario,
            })
            sample_index += 1

            if len(batch) >= batch_size:
                yield batch
                batch = []
                time.sleep(batch_size / sampling_rate)

        if batch:
            yield batch

        scenario_idx += 1
