import importlib.util
import json
from pathlib import Path

import numpy as np

from af_pinn_gen.data.signal_features import RHYTHM_TARGET_FILENAME, RHYTHM_TARGET_NAMES

spec = importlib.util.spec_from_file_location(
    "prepare_rhythm_targets", Path(__file__).parents[1] / "scripts/prepare_rhythm_targets.py",
)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def test_rebuild_preserves_legacy_files_and_reports_bridged_windows(tmp_path, monkeypatch):
    split = tmp_path / "train"
    split.mkdir()
    np.save(split / "signals.npy", np.zeros((1, 700), dtype=np.float32))
    legacy = split / "rhythm_targets.npy"
    legacy_names = split / "rhythm_target_names.npy"
    np.save(legacy, np.ones((1, 5)))
    np.save(legacy_names, RHYTHM_TARGET_NAMES[:5])
    original_bytes = legacy.read_bytes(), legacy_names.read_bytes()
    monkeypatch.setattr(prep, "detect_r_peaks", lambda x, fs: np.array([0, 70, 152, 472, 563, 639]))
    prep.prepare_split(split, fs=100., scale=5., overwrite=False)
    assert original_bytes == (legacy.read_bytes(), legacy_names.read_bytes())
    targets = np.load(split / RHYTHM_TARGET_FILENAME)
    np.testing.assert_allclose(targets[0], [135.830777, 1., -1., 135., 4., 2., 1.], rtol=1e-6)
    metadata = json.loads((split / "rhythm_targets_v2.json").read_text())
    assert metadata["version"] == 2
    assert metadata["windows_where_legacy_filtering_would_bridge_a_gap"] == 1
    assert metadata["detector_windows"] == 1
    # Default reruns also preserve existing v2 results.
    monkeypatch.setattr(prep, "detect_r_peaks", lambda *args: (_ for _ in ()).throw(AssertionError()))
    prep.prepare_split(split, fs=100., scale=5., overwrite=False)


def test_rebuild_reuses_preprocessing_annotations_and_resampling(tmp_path, monkeypatch):
    from af_pinn_gen.data import preprocess

    split = tmp_path / "train"
    raw = tmp_path / "raw"
    split.mkdir()
    raw.mkdir()
    (raw / "record1.hea").touch()
    np.save(split / "signals.npy", np.zeros((2, 700), dtype=np.float32))
    metadata = [
        {"record": "record1", "source_start": 1000, "source_fs": 200.},
        {"record": "record1", "source_start": 3000, "source_fs": 200.},
    ]
    (split / "meta.jsonl").write_text("\n".join(json.dumps(row) for row in metadata))
    peaks = 1000 + 2 * np.array([0, 70, 152, 472, 563, 639])
    monkeypatch.setattr(preprocess, "_qrs_samples", lambda record: peaks)
    # Second window has no annotations and must use the original detector fallback.
    monkeypatch.setattr(prep, "detect_r_peaks", lambda *args: np.array([0, 70, 390, 470]))
    prep.prepare_split(split, 100., 5., False, raw)
    targets = np.load(split / RHYTHM_TARGET_FILENAME)
    np.testing.assert_allclose(targets[0, :4], [135.830777, 1., -1., 135.], rtol=1e-6)
    assert targets[1, 5] == 0
    report = json.loads((split / "rhythm_targets_v2.json").read_text())
    assert report["annotation_windows"] == 1
    assert report["detector_windows"] == 1
