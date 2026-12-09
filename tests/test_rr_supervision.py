"""CPU regression tests for reference validity and legacy-file handling."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from af_pinn_gen.data.dataset import AFWindowDataset
from af_pinn_gen.data.signal_features import (
    RHYTHM_TARGET_FILENAME, RHYTHM_TARGET_NAMES, RHYTHM_TARGET_NAMES_FILENAME,
    rr_dynamic_targets,
)
from af_pinn_gen.losses import LossComputer


def _loss(target):
    waveform = torch.zeros(1, 1, 64)
    output = {
        "ecg": waveform, "fwave": waveform, "baseline": waveform,
        "morph_mu": torch.zeros(1, 2), "morph_logvar": torch.zeros(1, 2),
        "rhythm_mu": torch.zeros(1, 2), "rhythm_logvar": torch.zeros(1, 2),
        "beat_rr": torch.tensor([[.5, .9, .6, .8]], requires_grad=True),
        "beat_mask": torch.ones(1, 4, dtype=torch.bool),
    }
    batch = {"signal": waveform, "fwave": waveform,
             "rhythm_target": torch.tensor(np.asarray(target)[None], dtype=torch.float32)}
    config = {"waveform_l1": 0., "mrstft": 0., "stft_fft_sizes": [16],
              **{name: 1. for name in ("rhythm_rmssd", "rhythm_pnn50",
                                       "rhythm_lag1", "rhythm_delta_std")}}
    total, metrics = LossComputer(config)(output, batch, torch.nn.Identity(), 0, False)
    return total, metrics, output


def test_nonadjacent_valid_rr_cannot_activate_dynamic_losses():
    target = rr_dynamic_targets([0, 70, 390, 470], 100.)
    total, metrics, _ = _loss(target)
    assert total.item() == 0.
    assert all(metrics[name].item() == 0. for name in (
        "rhythm_rmssd", "rhythm_pnn50", "rhythm_lag1", "rhythm_delta_std"))


@pytest.mark.parametrize("peaks", [[0, 70, 150], [0, 75, 150, 225]])
def test_undefined_reference_correlation_is_masked(peaks):
    total, metrics, output = _loss(rr_dynamic_targets(peaks, 100.))
    assert metrics["rhythm_lag1"].item() == 0.
    assert metrics["rhythm_rmssd"].item() > 0.
    total.backward()
    assert torch.isfinite(output["beat_rr"].grad).all()


def test_valid_reference_produces_finite_dynamic_gradients():
    total, metrics, output = _loss(rr_dynamic_targets([0, 70, 152, 472, 563, 639], 100.))
    total.backward()
    assert total.item() > 0.
    assert metrics["rhythm_lag1"].item() > 0.
    assert torch.isfinite(output["beat_rr"].grad).all()
    assert output["beat_rr"].grad.abs().sum() > 0.


def test_legacy_targets_are_rejected_instead_of_silently_reused():
    with pytest.raises(RuntimeError, match="Legacy rhythm targets"):
        _loss([100., .5, .2, 90., 5.])


def test_dataset_prefers_versioned_targets_and_checks_column_names(tmp_path):
    split = tmp_path / "train"
    split.mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"target_fs": 100.}))
    for name, array in {
        "signals": np.zeros((1, 64)), "fwaves": np.zeros((1, 64)),
        "conditions": np.zeros((1, 5)), "rhythm_targets": np.ones((1, 5)),
    }.items():
        np.save(split / f"{name}.npy", array)
    assert AFWindowDataset(tmp_path, "train")[0]["rhythm_target"].shape == (5,)
    target = rr_dynamic_targets([0, 70, 390, 470], 100.)
    np.save(split / RHYTHM_TARGET_FILENAME, target[None])
    np.save(split / RHYTHM_TARGET_NAMES_FILENAME, RHYTHM_TARGET_NAMES)
    np.testing.assert_array_equal(AFWindowDataset(tmp_path, "train")[0]["rhythm_target"], target)
    np.save(split / RHYTHM_TARGET_NAMES_FILENAME, RHYTHM_TARGET_NAMES[::-1])
    with pytest.raises(ValueError, match="Invalid v2 rhythm target schema"):
        AFWindowDataset(tmp_path, "train")
