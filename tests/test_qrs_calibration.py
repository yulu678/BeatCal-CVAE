import numpy as np

from af_pinn_gen.data.signal_features import DEFAULT_RANGES, normalize_conditions
from af_pinn_gen.qrs_calibration import fit_robust_qrs_calibration


def test_robust_qrs_calibration_is_monotone_and_resists_outliers():
    rng = np.random.default_rng(19)
    amplitude = np.linspace(0.1, 3.0, 500)
    physical = np.column_stack(
        [
            np.full_like(amplitude, 90.0),
            np.full_like(amplitude, 0.2),
            np.full_like(amplitude, 6.0),
            amplitude,
            np.full_like(amplitude, 0.03),
        ]
    )
    prominence = 0.20 + 0.55 * amplitude + rng.normal(0.0, 0.05, len(amplitude))
    prominence[[4, 250, 495]] = [0.001, 100.0, 80.0]
    targets = np.column_stack(
        [prominence, np.ones_like(prominence), np.full_like(prominence, 12.0)]
    )

    fit = fit_robust_qrs_calibration(
        normalize_conditions(physical, DEFAULT_RANGES),
        targets,
        DEFAULT_RANGES,
        num_bins=9,
    )

    assert fit.num_valid == len(amplitude)
    assert len(fit.condition_knots_mv) >= 2
    assert np.all(np.diff(fit.condition_knots_mv) > 0.0)
    assert np.all(np.diff(fit.target_knots_mv) >= 0.0)
    assert max(fit.target_knots_mv) < 3.0


def test_robust_qrs_calibration_ignores_invalid_targets():
    amplitude = np.linspace(0.1, 2.0, 60)
    physical = np.column_stack(
        [
            np.full_like(amplitude, 90.0),
            np.full_like(amplitude, 0.2),
            np.full_like(amplitude, 6.0),
            amplitude,
            np.full_like(amplitude, 0.03),
        ]
    )
    targets = np.column_stack(
        [0.2 + amplitude, np.ones_like(amplitude), np.ones_like(amplitude)]
    )
    targets[:5, 0] = np.nan
    targets[5:8, 2] = 0.0
    fit = fit_robust_qrs_calibration(
        normalize_conditions(physical, DEFAULT_RANGES),
        targets,
        DEFAULT_RANGES,
        num_bins=5,
    )
    assert fit.num_valid == 52
