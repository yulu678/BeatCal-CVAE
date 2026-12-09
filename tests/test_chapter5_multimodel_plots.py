import importlib.util
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location("chapter5_plot", Path(__file__).parents[1] / "scripts/plot_chapter5_multimodel.py")
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def test_invalid_rr_is_explicit_not_an_artificial_reference_point():
    result = plot.rr_window(np.array([100]), 250.)
    assert not result["valid"]
    assert np.isnan(result["lag"])
    assert result["rr"].size == 0


def test_rr_bounds_and_lag_use_same_detector_interval_definition():
    peaks = np.array([0, 100, 300, 425, 600])
    result = plot.rr_window(peaks, 250.)
    rr = np.diff(peaks) / 250.
    assert result["valid"]
    np.testing.assert_allclose(result["delta"], np.diff(rr))
    np.testing.assert_allclose(result["lag"], np.corrcoef(rr[:-1], rr[1:])[0, 1])


def test_plot_features_never_join_across_rejected_intervals():
    result = plot.rr_window(np.array([0, 70, 152, 472, 563, 639]), 100.)
    np.testing.assert_allclose(result["delta"], [.12, -.15])
    np.testing.assert_allclose(result["lag"], -1.)
    isolated = plot.rr_window(np.array([0, 70, 390, 470]), 100.)
    assert not isolated["valid"]
    assert isolated["delta"].size == 0
    assert plot.VERSION == 2


def test_outside_plot_domain_is_counted_without_changing_validity():
    data = {"valid": np.array([True, True, False]), "hr": np.array([100., 230., 90.]), "cv": np.array([.2, .3, .15])}
    np.testing.assert_array_equal(plot.inside(data, (35., 220., 0., .6)), [True, False, False])
    assert data["valid"].sum() == 2


def test_histogram_does_not_renormalize_away_outside_values():
    y = plot.normalized_hist(np.array([-2., .25, .75, 2.]), np.array([0., .5, 1.]))
    assert np.isclose(np.sum(y * .5), .5)


def test_reference_contour_uses_only_valid_windows():
    real = {"valid": np.array([True, True, False]), "hr": np.array([90., 110., 200.]), "cv": np.array([.2, .3, .5])}
    _, _, smooth, threshold = plot.reference_contour(real, (35., 220., 0., .6))
    assert np.isclose(smooth.sum(), 2.)
    assert threshold > 0
