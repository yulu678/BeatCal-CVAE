from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import signal


CONDITION_NAMES = ("mean_hr", "rr_cv", "fwave_hz", "amplitude_mv", "noise_mv")
RHYTHM_TARGET_VERSION = 2
RHYTHM_TARGET_FILENAME = "rhythm_targets_v2.npy"
RHYTHM_TARGET_NAMES_FILENAME = "rhythm_target_names_v2.npy"
RHYTHM_TARGET_NAMES = (
    "rmssd_ms",
    "pnn50",
    "rr_lag1",
    "delta_rr_std_ms",
    "num_valid_rr",
    "num_valid_pairs",
    "rr_lag1_valid",
)
QRS_MORPHOLOGY_TARGET_NAMES = (
    "prominence_mv",
    "positive_polarity",
    "num_r_peaks",
)
DEFAULT_RANGES: dict[str, tuple[float, float]] = {
    "mean_hr": (35.0, 220.0),
    "rr_cv": (0.0, 0.60),
    "fwave_hz": (3.0, 12.0),
    "amplitude_mv": (0.05, 5.0),
    "noise_mv": (0.0, 0.50),
}


@dataclass(frozen=True)
class WindowFeatures:
    mean_hr: float
    rr_cv: float
    fwave_hz: float
    amplitude_mv: float
    noise_mv: float
    sdnn_ms: float
    rmssd_ms: float
    rr_sample_entropy: float
    fwave_power: float
    fwave_spectral_entropy: float
    num_r_peaks: int

    def conditions(self) -> np.ndarray:
        return np.asarray(
            [self.mean_hr, self.rr_cv, self.fwave_hz, self.amplitude_mv, self.noise_mv],
            dtype=np.float32,
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "mean_hr": self.mean_hr,
            "rr_cv": self.rr_cv,
            "fwave_hz": self.fwave_hz,
            "amplitude_mv": self.amplitude_mv,
            "noise_mv": self.noise_mv,
            "sdnn_ms": self.sdnn_ms,
            "rmssd_ms": self.rmssd_ms,
            "rr_sample_entropy": self.rr_sample_entropy,
            "fwave_power": self.fwave_power,
            "fwave_spectral_entropy": self.fwave_spectral_entropy,
            "num_r_peaks": self.num_r_peaks,
        }


def _sos_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    if x.size < 32:
        return signal.sosfilt(sos, x).astype(np.float32)
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def interpolate_nonfinite(x: np.ndarray) -> np.ndarray:
    """Replace WFDB gaps before filtering so one NaN cannot poison a full window."""
    x = np.asarray(x, dtype=np.float32).copy()
    finite = np.isfinite(x)
    if np.all(finite):
        return x
    if not np.any(finite):
        return np.zeros_like(x)
    missing = np.flatnonzero(~finite)
    available = np.flatnonzero(finite)
    x[missing] = np.interp(missing, available, x[available])
    return x


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    high = min(high, fs * 0.49)
    low = max(low, 0.01)
    if low >= high:
        return np.asarray(x, dtype=np.float32)
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return _sos_filter(interpolate_nonfinite(x).astype(np.float64), sos)


def detect_r_peaks(ecg_mv: np.ndarray, fs: float) -> np.ndarray:
    """A conservative detector used only when database QRS annotations are unavailable."""
    qrs = bandpass(ecg_mv, fs, 5.0, min(25.0, fs * 0.45), order=3)
    derivative = np.diff(qrs, prepend=qrs[0])
    energy = derivative**2
    width = max(1, int(round(0.12 * fs)))
    envelope = np.convolve(energy, np.ones(width) / width, mode="same")
    threshold = float(np.median(envelope) + 2.5 * np.median(np.abs(envelope - np.median(envelope))))
    peaks, _ = signal.find_peaks(
        envelope,
        distance=max(1, int(round(0.25 * fs))),
        height=max(threshold, np.finfo(float).eps),
        prominence=max(threshold * 0.25, np.finfo(float).eps),
    )
    # Snap the energy peak to the largest absolute ECG deflection in a small window.
    snapped: list[int] = []
    radius = max(1, int(round(0.06 * fs)))
    for peak in peaks:
        left, right = max(0, peak - radius), min(ecg_mv.size, peak + radius + 1)
        snapped.append(left + int(np.argmax(np.abs(qrs[left:right]))))
    return np.unique(np.asarray(snapped, dtype=np.int64))


def qrs_local_morphology_targets(
    ecg_mv: np.ndarray,
    r_peaks: Sequence[int],
    fs: float,
) -> np.ndarray:
    """Return annotation/detector-anchored QRS prominence and polarity.

    Prominence is the median absolute R deflection relative to a robust local
    baseline outside the central QRS neighbourhood.  Polarity is one for a
    predominantly upright QRS and zero for a predominantly inverted QRS.  The
    final count lets training mask windows where no reliable beat was found.
    """
    ecg_mv = np.asarray(ecg_mv, dtype=np.float32)
    peaks = np.asarray(r_peaks, dtype=np.int64)
    peaks = peaks[(peaks >= 0) & (peaks < ecg_mv.size)]
    outer = max(2, int(round(0.16 * fs)))
    inner = max(1, int(round(0.05 * fs)))
    snap_radius = max(1, int(round(0.04 * fs)))
    signed_deflections: list[float] = []
    for peak in peaks:
        left = max(0, int(peak) - outer)
        right = min(ecg_mv.size, int(peak) + outer + 1)
        baseline_values = np.concatenate(
            [
                ecg_mv[left : max(left, int(peak) - inner)],
                ecg_mv[min(right, int(peak) + inner + 1) : right],
            ]
        )
        if baseline_values.size:
            baseline = float(np.median(baseline_values))
            snap_left = max(0, int(peak) - snap_radius)
            snap_right = min(ecg_mv.size, int(peak) + snap_radius + 1)
            local = ecg_mv[snap_left:snap_right] - baseline
            snapped = int(np.argmax(np.abs(local)))
            signed_deflections.append(float(local[snapped]))
    if not signed_deflections:
        return np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    signed = np.asarray(signed_deflections, dtype=np.float32)
    prominence = float(np.median(np.abs(signed)))
    positive = float(np.median(signed) >= 0.0)
    return np.asarray(
        [prominence, positive, float(signed.size)], dtype=np.float32
    )


def suppress_qrs(ecg_mv: np.ndarray, r_peaks: Sequence[int], fs: float) -> np.ndarray:
    residual = np.asarray(ecg_mv, dtype=np.float32).copy()
    mask = np.zeros(residual.size, dtype=bool)
    before, after = int(round(0.08 * fs)), int(round(0.12 * fs))
    for peak in r_peaks:
        mask[max(0, int(peak) - before) : min(residual.size, int(peak) + after + 1)] = True
    keep = np.flatnonzero(~mask)
    missing = np.flatnonzero(mask)
    if keep.size >= 2 and missing.size:
        residual[missing] = np.interp(missing, keep, residual[keep])
    return residual


def dominant_fwave(
    ecg_mv: np.ndarray,
    r_peaks: Sequence[int],
    fs: float,
) -> tuple[float, np.ndarray, float, float]:
    residual = suppress_qrs(ecg_mv, r_peaks, fs)
    residual = bandpass(residual, fs, 3.0, min(12.0, fs * 0.45), order=4)
    nperseg = min(residual.size, max(64, int(round(4 * fs))))
    frequencies, power = signal.welch(residual, fs=fs, nperseg=nperseg)
    band = (frequencies >= 3.0) & (frequencies <= min(12.0, fs * 0.45))
    if np.any(band):
        band_frequencies = frequencies[band]
        band_power = power[band]
        dominant = float(band_frequencies[np.argmax(band_power)])
        trapezoid = getattr(np, "trapezoid", np.trapz)
        integrated_power = float(trapezoid(band_power, band_frequencies))
        probabilities = band_power / max(float(np.sum(band_power)), np.finfo(float).eps)
        spectral_entropy = float(
            -np.sum(probabilities * np.log(probabilities + np.finfo(float).eps))
            / max(np.log(len(probabilities)), 1.0)
        )
    else:
        dominant, integrated_power, spectral_entropy = 6.0, 0.0, 0.0
    return dominant, residual.astype(np.float32), integrated_power, spectral_entropy


def sample_entropy(
    values: np.ndarray, dimension: int = 2, valid_mask: np.ndarray | None = None,
) -> float:
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    if valid.sum() <= dimension + 1 or np.std(values[valid]) < 1e-8:
        return 0.0
    tolerance = 0.2 * np.std(values[valid])

    def matches(length: int) -> int:
        templates = np.asarray([
            values[index : index + length]
            for index in range(values.size - length + 1)
            if np.all(valid[index : index + length])
        ])
        if len(templates) < 2:
            return 0
        distances = np.max(np.abs(templates[:, None, :] - templates[None, :, :]), axis=-1)
        return int(np.sum(np.triu(distances <= tolerance, k=1)))

    count_m = matches(dimension)
    count_m1 = matches(dimension + 1)
    if count_m == 0:
        return 0.0
    return float(np.clip(-np.log((count_m1 + 1e-8) / count_m), 0.0, 20.0))


@dataclass(frozen=True)
class RRStatistics:
    """Marginal intervals and observed adjacent pairs, without closing gaps."""

    valid_rr: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @property
    def delta(self) -> np.ndarray:
        return self.right - self.left

    @property
    def rmssd_ms(self) -> float:
        return float(np.sqrt(np.mean(self.delta**2)) * 1000.0) if self.left.size else 0.0

    @property
    def pnn50(self) -> float:
        return float(np.mean(np.abs(self.delta) > 0.05)) if self.left.size else 0.0

    @property
    def delta_std_ms(self) -> float:
        return float(np.std(self.delta) * 1000.0) if self.left.size else 0.0

    @property
    def lag1(self) -> float:
        if self.left.size < 2 or np.std(self.left) <= 1e-8 or np.std(self.right) <= 1e-8:
            return float("nan")
        return float(np.corrcoef(self.left, self.right)[0, 1])


def rr_statistics(rr: np.ndarray, valid_mask: np.ndarray | None = None) -> RRStatistics:
    """Use [0.25, 2.5] s intervals; dynamic statistics retain original adjacency.

    ``valid_mask`` can additionally exclude inactive beats without concatenating
    the remaining intervals. It must refer to the original interval positions.
    """
    rr = np.asarray(rr, dtype=float)
    if rr.ndim != 1:
        raise ValueError("RR intervals must be a one-dimensional sequence")
    valid = np.isfinite(rr) & (rr >= 0.25) & (rr <= 2.5)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != rr.shape:
            raise ValueError("RR validity mask must have the same shape as RR intervals")
        valid &= mask
    pairs = valid[:-1] & valid[1:]
    return RRStatistics(rr[valid], rr[:-1][pairs], rr[1:][pairs])


def rr_dynamic_targets(
    r_peaks: Sequence[int],
    fs: float,
) -> np.ndarray:
    """Return fixed-size beat-dynamics targets for differentiable V5 supervision.

    Version 2 preserves original adjacency. Counts and a correlation-validity
    flag mask unavailable statistics; stored numeric placeholders are zero.
    """
    peaks = np.asarray(r_peaks, dtype=np.int64)
    rr = np.diff(peaks) / float(fs)
    stats = rr_statistics(rr)
    lag1 = stats.lag1
    lag_valid = bool(np.isfinite(lag1))
    return np.asarray(
        [stats.rmssd_ms, stats.pnn50, lag1 if lag_valid else 0.0,
         stats.delta_std_ms, float(stats.valid_rr.size), float(stats.left.size), float(lag_valid)],
        dtype=np.float32,
    )


def extract_window_features(
    ecg_mv: np.ndarray,
    fs: float,
    r_peaks: Sequence[int] | None = None,
) -> tuple[WindowFeatures, np.ndarray]:
    ecg_mv = np.asarray(ecg_mv, dtype=np.float32)
    peaks = detect_r_peaks(ecg_mv, fs) if r_peaks is None else np.asarray(r_peaks, dtype=np.int64)
    peaks = peaks[(peaks >= 0) & (peaks < ecg_mv.size)]
    rr = np.diff(peaks) / fs
    stats = rr_statistics(rr)
    valid_rr = stats.valid_rr
    if valid_rr.size:
        mean_rr = float(np.mean(valid_rr))
        mean_hr = 60.0 / max(mean_rr, 1e-6)
        rr_cv = float(np.std(valid_rr) / max(mean_rr, 1e-6))
        sdnn_ms = float(np.std(valid_rr) * 1000.0)
        rmssd_ms = stats.rmssd_ms
    else:
        mean_hr, rr_cv, sdnn_ms, rmssd_ms = 90.0, 0.15, 0.0, 0.0

    fwave_hz, fwave, fwave_power, fwave_spectral_entropy = dominant_fwave(ecg_mv, peaks, fs)
    low, high = np.percentile(ecg_mv, [5.0, 95.0])
    amplitude_mv = float(max((high - low) / 2.0, 0.01))
    if fs > 80:
        noise = bandpass(ecg_mv, fs, 35.0, min(0.45 * fs, 80.0), order=3)
        noise_mv = float(np.sqrt(np.mean(noise**2)))
    else:
        noise_mv = 0.0
    features = WindowFeatures(
        mean_hr=float(np.clip(mean_hr, 20.0, 300.0)),
        rr_cv=float(np.clip(rr_cv, 0.0, 2.0)),
        fwave_hz=fwave_hz,
        amplitude_mv=amplitude_mv,
        noise_mv=noise_mv,
        sdnn_ms=sdnn_ms,
        rmssd_ms=rmssd_ms,
        rr_sample_entropy=sample_entropy(rr, valid_mask=(rr >= 0.25) & (rr <= 2.5)),
        fwave_power=fwave_power,
        fwave_spectral_entropy=fwave_spectral_entropy,
        num_r_peaks=int(peaks.size),
    )
    return features, fwave


def _range_dict(ranges: Mapping[str, Sequence[float]] | None) -> dict[str, tuple[float, float]]:
    source = DEFAULT_RANGES if ranges is None else ranges
    return {name: (float(source[name][0]), float(source[name][1])) for name in CONDITION_NAMES}


def normalize_conditions(
    values: np.ndarray,
    ranges: Mapping[str, Sequence[float]] | None = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    bounds = _range_dict(ranges)
    low = np.asarray([bounds[name][0] for name in CONDITION_NAMES], dtype=np.float32)
    high = np.asarray([bounds[name][1] for name in CONDITION_NAMES], dtype=np.float32)
    return np.clip((values - low) / np.maximum(high - low, 1e-8), 0.0, 1.0).astype(np.float32)


def denormalize_conditions(
    values: np.ndarray,
    ranges: Mapping[str, Sequence[float]] | None = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    bounds = _range_dict(ranges)
    low = np.asarray([bounds[name][0] for name in CONDITION_NAMES], dtype=np.float32)
    high = np.asarray([bounds[name][1] for name in CONDITION_NAMES], dtype=np.float32)
    return values * (high - low) + low

