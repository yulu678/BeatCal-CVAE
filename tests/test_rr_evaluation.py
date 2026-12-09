import importlib.util
from pathlib import Path

import numpy as np


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coverage_and_paper_package_share_original_adjacent_pairs(monkeypatch):
    peaks = np.array([0, 70, 152, 472, 563, 639])
    signals = np.zeros((2, 700), dtype=np.float32)
    coverage = _script("analyze_rhythm_coverage")
    package = _script("build_final_paper_package")
    for module in (coverage, package):
        monkeypatch.setattr(module, "detect_r_peaks", lambda *args: peaks)
    features, rr, delta, fraction = coverage._rhythm_features(signals, 100., 5., "test")
    np.testing.assert_allclose(features["rmssd_ms"], 135.830777, rtol=1e-6)
    np.testing.assert_allclose(features["rr_lag1"], -1.)
    np.testing.assert_allclose(delta, [.12, -.15, .12, -.15])
    assert fraction == 1.
    package_features, package_rr, package_delta = package._signal_rhythm_features(signals, 100., 5.)
    np.testing.assert_allclose(package_features["rr_lag1"], features["rr_lag1"])
    np.testing.assert_allclose(package_rr, rr)
    np.testing.assert_allclose(package_delta, delta)


def test_diagnostic_schedule_mask_does_not_close_inactive_gaps():
    diagnostic = _script("diagnose_rhythm_realization")
    assert diagnostic._rr_metrics(np.array([.7, 3.2, .8])) is None
    rr = np.array([.7, .82, .5, .91, .76])
    mask = np.array([True, True, False, True, True])
    measured = diagnostic._rr_metrics(rr, mask)
    np.testing.assert_allclose(measured["rmssd_ms"], 135.830777, rtol=1e-6)
    np.testing.assert_allclose(measured["rr_lag1"], -1.)
