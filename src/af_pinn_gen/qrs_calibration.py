from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .data.signal_features import CONDITION_NAMES, denormalize_conditions


@dataclass(frozen=True)
class RobustQRSCalibration:
    """Training-set-only monotone map from amplitude condition to QRS prominence."""

    condition_knots_mv: tuple[float, ...]
    target_knots_mv: tuple[float, ...]
    num_valid: int
    amplitude_clip_mv: tuple[float, float]
    prominence_clip_mv: tuple[float, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "condition_knots_mv": list(self.condition_knots_mv),
            "target_knots_mv": list(self.target_knots_mv),
            "num_valid": self.num_valid,
            "amplitude_clip_mv": list(self.amplitude_clip_mv),
            "prominence_clip_mv": list(self.prominence_clip_mv),
        }


def _weighted_isotonic(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators fit for a nondecreasing sequence."""

    levels: list[float] = []
    masses: list[float] = []
    starts: list[int] = []
    ends: list[int] = []
    for index, (value, weight) in enumerate(zip(values, weights, strict=True)):
        levels.append(float(value))
        masses.append(float(weight))
        starts.append(index)
        ends.append(index + 1)
        while len(levels) >= 2 and levels[-2] > levels[-1]:
            combined_mass = masses[-2] + masses[-1]
            combined_level = (
                levels[-2] * masses[-2] + levels[-1] * masses[-1]
            ) / max(combined_mass, np.finfo(float).eps)
            levels[-2:] = [combined_level]
            masses[-2:] = [combined_mass]
            ends[-2:] = [ends[-1]]
            starts.pop()

    fitted = np.empty(len(values), dtype=np.float64)
    for level, start, end in zip(levels, starts, ends, strict=True):
        fitted[start:end] = level
    return fitted


def fit_robust_qrs_calibration(
    normalized_conditions: np.ndarray,
    morphology_targets: np.ndarray,
    condition_ranges: Mapping[str, Sequence[float]],
    *,
    num_bins: int = 11,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> RobustQRSCalibration:
    """Fit a winsorized, binned and isotonic QRS-amplitude calibration.

    Only the amplitude condition and annotation-anchored training targets are
    consumed.  Database identity, validation data and external AFDB samples
    never enter the fit.
    """

    conditions = np.asarray(normalized_conditions, dtype=np.float64)
    targets = np.asarray(morphology_targets, dtype=np.float64)
    if conditions.ndim != 2 or conditions.shape[1] != len(CONDITION_NAMES):
        raise ValueError("conditions must have shape [N, 5]")
    if targets.ndim != 2 or targets.shape[1] < 3:
        raise ValueError("morphology_targets must have at least three columns")
    if len(conditions) != len(targets):
        raise ValueError("conditions and morphology_targets must have equal length")
    if num_bins < 3:
        raise ValueError("num_bins must be at least three")
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("quantile bounds must satisfy 0 <= low < high <= 1")

    physical = denormalize_conditions(conditions, condition_ranges).astype(
        np.float64
    )
    amplitude = physical[:, CONDITION_NAMES.index("amplitude_mv")]
    prominence = targets[:, 0]
    valid = (
        np.isfinite(amplitude)
        & np.isfinite(prominence)
        & (prominence > 0.0)
        & np.isfinite(targets[:, 2])
        & (targets[:, 2] >= 1.0)
    )
    amplitude = amplitude[valid]
    prominence = prominence[valid]
    if amplitude.size < max(32, num_bins * 3):
        raise ValueError(
            f"Too few valid QRS targets for calibration: {amplitude.size}"
        )

    amplitude_bounds = np.quantile(
        amplitude, [lower_quantile, upper_quantile]
    )
    prominence_bounds = np.quantile(
        prominence, [lower_quantile, upper_quantile]
    )
    amplitude = np.clip(amplitude, *amplitude_bounds)
    prominence = np.clip(prominence, *prominence_bounds)

    edges = np.quantile(amplitude, np.linspace(0.0, 1.0, num_bins + 1))
    # Quantized condition values can produce repeated edges.  Assigning by
    # searchsorted and retaining occupied bins handles them deterministically.
    bin_index = np.searchsorted(edges[1:-1], amplitude, side="right")
    x_values: list[float] = []
    y_values: list[float] = []
    counts: list[float] = []
    for index in range(num_bins):
        selected = bin_index == index
        if np.any(selected):
            x_values.append(float(np.median(amplitude[selected])))
            y_values.append(float(np.median(prominence[selected])))
            counts.append(float(np.count_nonzero(selected)))

    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    weight = np.asarray(counts, dtype=np.float64)
    if x.size < 2:
        raise ValueError("Calibration requires at least two occupied bins")

    # Merge repeated x knots before isotonic regression.
    unique_x, inverse = np.unique(x, return_inverse=True)
    merged_y = np.zeros_like(unique_x)
    merged_weight = np.zeros_like(unique_x)
    for index in range(unique_x.size):
        selected = inverse == index
        merged_weight[index] = np.sum(weight[selected])
        merged_y[index] = np.average(y[selected], weights=weight[selected])
    fitted = _weighted_isotonic(merged_y, merged_weight)
    fitted = np.clip(fitted, *prominence_bounds)

    return RobustQRSCalibration(
        condition_knots_mv=tuple(float(value) for value in unique_x),
        target_knots_mv=tuple(float(value) for value in fitted),
        num_valid=int(amplitude.size),
        amplitude_clip_mv=(float(amplitude_bounds[0]), float(amplitude_bounds[1])),
        prominence_clip_mv=(
            float(prominence_bounds[0]),
            float(prominence_bounds[1]),
        ),
    )
