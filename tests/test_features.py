import numpy as np

from af_pinn_gen.data.signal_features import (
    CONDITION_NAMES,
    RHYTHM_TARGET_NAMES,
    denormalize_conditions,
    extract_window_features,
    qrs_local_morphology_targets,
    interpolate_nonfinite,
    normalize_conditions,
    rr_dynamic_targets,
    rr_statistics,
    sample_entropy,
)


def test_condition_round_trip():
    values = np.asarray([[90.0, 0.25, 6.0, 1.0, 0.05]], dtype=np.float32)
    recovered = denormalize_conditions(normalize_conditions(values))
    np.testing.assert_allclose(recovered, values, rtol=1e-5, atol=1e-5)
    assert recovered.shape[-1] == len(CONDITION_NAMES)


def test_synthetic_feature_extraction_is_finite():
    fs = 250.0
    time = np.arange(int(10 * fs)) / fs
    ecg = 0.05 * np.sin(2 * np.pi * 6.0 * time)
    r_peaks = np.arange(int(fs), len(time), int(0.7 * fs))
    ecg[r_peaks] += 1.0
    features, residual = extract_window_features(ecg.astype(np.float32), fs, r_peaks)
    assert np.all(np.isfinite(features.conditions()))
    assert residual.shape == ecg.shape
    assert 70.0 < features.mean_hr < 100.0


def test_nonfinite_samples_are_interpolated():
    values = np.asarray([0.0, np.nan, 2.0, np.inf, 4.0], dtype=np.float32)
    cleaned = interpolate_nonfinite(values)
    assert np.all(np.isfinite(cleaned))
    np.testing.assert_allclose(cleaned, [0.0, 1.0, 2.0, 3.0, 4.0])


def test_rr_dynamic_targets_capture_alternating_intervals():
    fs = 1000.0
    intervals = np.asarray([0.5, 0.8, 0.5, 0.8, 0.5])
    peaks = np.rint(np.concatenate([[0.0], np.cumsum(intervals)]) * fs).astype(int)
    targets = rr_dynamic_targets(peaks, fs)
    assert targets.shape == (len(RHYTHM_TARGET_NAMES),)
    assert targets[0] > 250.0
    assert targets[1] == 1.0
    assert targets[2] < -0.9
    assert targets[4] == len(intervals)
    assert targets[5] == len(intervals) - 1
    assert targets[6] == 1


def test_invalid_rr_does_not_create_an_artificial_adjacent_pair():
    # The only observed valid changes are +120 ms and -150 ms.
    peaks = np.array([0, 70, 152, 472, 563, 639])
    targets = rr_dynamic_targets(peaks, 100.0)
    np.testing.assert_allclose(
        targets, [135.830777, 1.0, -1.0, 135.0, 4.0, 2.0, 1.0], rtol=1e-6,
    )
    features, _ = extract_window_features(np.zeros(700), 100.0, peaks)
    np.testing.assert_allclose(features.rmssd_ms, targets[0], rtol=1e-6)
    np.testing.assert_allclose(features.mean_hr, 60.0 / .7975)
    np.testing.assert_allclose(features.rr_cv, np.std([.70, .82, .91, .76]) / .7975)


def test_isolated_valid_intervals_have_no_dynamic_supervision():
    targets = rr_dynamic_targets([0, 70, 390, 470], 100.0)
    np.testing.assert_array_equal(targets, [0., 0., 0., 0., 2., 0., 0.])


def test_one_pair_and_constant_pairs_have_no_correlation_target():
    one_pair = rr_dynamic_targets([0, 70, 150], 100.)
    assert one_pair[5] == 1
    assert one_pair[6] == 0
    constant = rr_dynamic_targets([0, 75, 150, 225], 100.)
    assert constant[5] == 2
    assert constant[6] == 0
    assert np.isfinite(constant).all()


def test_all_valid_rr_statistics_retain_existing_numerical_definition():
    rr = np.array([.7, .8, .9, .6, .8])
    targets = rr_dynamic_targets(np.rint(np.r_[0., np.cumsum(rr)] * 1000), 1000.)
    delta = np.diff(rr)
    expected = [np.sqrt(np.mean(delta**2)) * 1000., np.mean(np.abs(delta) > .05),
                np.corrcoef(rr[:-1], rr[1:])[0, 1], np.std(delta) * 1000.]
    np.testing.assert_allclose(targets[:4], expected, rtol=1e-6)


def test_rr_statistics_handle_empty_nonfinite_bounds_and_inactive_gaps():
    assert rr_statistics(np.array([])).delta.size == 0
    values = np.array([np.nan, .25, 2.5, np.inf, .7, .8, .9])
    stats = rr_statistics(values, np.array([1, 1, 1, 1, 1, 0, 1], dtype=bool))
    np.testing.assert_allclose(stats.delta, [2.25])
    np.testing.assert_allclose(stats.valid_rr, [.25, 2.5, .7, .9])


def test_entropy_templates_do_not_bridge_invalid_or_masked_intervals():
    values = np.array([.5, .7, 3.0, .5, .7, .5])
    valid = (values >= .25) & (values <= 2.5)
    # Two matching length-2 templates, only one length-3 template (no pair).
    assert sample_entropy(values, valid_mask=valid) > 10.
    assert sample_entropy(values, valid_mask=valid) != sample_entropy(values[valid])
    all_valid = np.array([.5, .7, .5, .7, .5])
    assert sample_entropy(all_valid) == sample_entropy(all_valid, valid_mask=np.ones(5, bool))


def test_local_qrs_targets_capture_prominence_and_inverted_polarity():
    fs = 250.0
    ecg = np.zeros(1000, dtype=np.float32)
    peaks = np.asarray([125, 375, 625, 875])
    ecg[peaks] = -1.25
    targets = qrs_local_morphology_targets(ecg, peaks, fs)
    assert targets.shape == (3,)
    np.testing.assert_allclose(targets[0], 1.25, atol=1e-6)
    assert targets[1] == 0.0
    assert targets[2] == len(peaks)

