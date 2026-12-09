from __future__ import annotations

import numpy as np
from scipy import signal


def _von_mises(phase: np.ndarray, center: float, concentration: float) -> np.ndarray:
    return np.exp(concentration * (np.cos(phase - center) - 1.0))


def _parameter_array(value: float | np.ndarray, size: int, name: str) -> np.ndarray:
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        return np.full(size, float(values), dtype=float)
    values = values.reshape(-1)
    if len(values) != size:
        raise ValueError(f"{name} must be scalar or contain {size} values")
    return values


def generate_af_ecgsyn(
    num_samples: int,
    fs: float = 250.0,
    duration_seconds: float = 10.0,
    mean_hr: float | np.ndarray = 90.0,
    rr_cv: float | np.ndarray = 0.25,
    fwave_hz: float | np.ndarray = 6.0,
    amplitude_mv: float | np.ndarray = 1.0,
    noise_mv: float | np.ndarray = 0.05,
    amplitude_scale_mv: float = 5.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate a transparent non-neural AF-ECGSYN comparison baseline.

    Parameters may be scalars or one value per requested sample.  Signals are
    returned in the same fixed normalized units as the learned generators;
    multiplying them by ``amplitude_scale_mv`` recovers millivolts.
    """
    rng = np.random.default_rng(seed)
    length = int(round(fs * duration_seconds))
    time = np.arange(length) / fs
    heart_rates = _parameter_array(mean_hr, num_samples, "mean_hr")
    rr_cvs = _parameter_array(rr_cv, num_samples, "rr_cv")
    fwave_frequencies = _parameter_array(fwave_hz, num_samples, "fwave_hz")
    amplitudes = _parameter_array(amplitude_mv, num_samples, "amplitude_mv")
    noise_levels = _parameter_array(noise_mv, num_samples, "noise_mv")
    outputs = []
    for index in range(num_samples):
        white = rng.normal(size=length)
        variation = signal.sosfiltfilt(
            signal.butter(2, 0.8, btype="lowpass", fs=fs, output="sos"), white
        )
        variation /= max(np.std(variation), 1e-6)
        frequency = np.clip(
            heart_rates[index] / 60.0 * (1.0 + rr_cvs[index] * variation),
            0.5,
            3.67,
        )
        phase = 2.0 * np.pi * np.cumsum(frequency) / fs + rng.uniform(-np.pi, np.pi)
        ventricular_shape = (
            -0.18 * _von_mises(phase, -0.20, 90.0)
            + 1.00 * _von_mises(phase, 0.0, 150.0)
            - 0.28 * _von_mises(phase, 0.20, 100.0)
            + 0.34 * _von_mises(phase, 1.55, 12.0)
        )
        low, high = np.percentile(ventricular_shape, [5.0, 95.0])
        half_range = max(float(high - low) / 2.0, 1e-6)
        ventricular = ventricular_shape * (max(amplitudes[index], 0.01) / half_range)
        fwave = np.zeros(length)
        for offset in (-0.7, 0.0, 0.7):
            fwave += 0.012 * np.sin(
                2.0 * np.pi * (fwave_frequencies[index] + offset) * time
                + rng.uniform(0, 2 * np.pi)
            )
        baseline = 0.02 * np.sin(
            2.0 * np.pi * 0.25 * time + rng.uniform(0, 2 * np.pi)
        )
        noise = rng.normal(scale=max(noise_levels[index], 0.0), size=length)
        ecg_mv = ventricular + fwave + baseline + noise
        outputs.append((ecg_mv / amplitude_scale_mv).astype(np.float32))
    return np.stack(outputs)
