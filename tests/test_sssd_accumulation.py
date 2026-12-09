from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from af_pinn_gen.external_baselines import sssd_ecg


def _run_training(tmp_path, monkeypatch, batch_size, accumulation, nonfinite=False):
    signals = torch.arange(64, dtype=torch.float32).reshape(8, 1, 8) / 64
    seen = []

    def loss_fn(model, criterion, batch, diffusion):
        audio, _ = batch
        seen.append(len(audio))
        loss = criterion(model(audio), audio * 0.3)
        return loss * float("nan") if nonfinite else loss

    def build_model(config, device):
        model = torch.nn.Conv1d(1, 1, 1, bias=False).to(device)
        return model, SimpleNamespace(training_loss_label=loss_fn), {}

    monkeypatch.setattr(sssd_ecg, "ExternalSignalDataset", lambda *args: signals)
    monkeypatch.setattr(sssd_ecg, "build_model", build_model)
    monkeypatch.setattr(sssd_ecg, "official_revision", lambda *args: "test-revision")
    config = {
        "seed": 42,
        "output_dir": str(tmp_path),
        "external_repo": "unused",
        "data": {"root": "unused", "split": "train", "target_fs": 8, "duration_seconds": 1},
        "model": {"s4_lmax": 8},
        "train": {
            "batch_size": batch_size,
            "gradient_accumulation_steps": accumulation,
            "learning_rate": 0.001,
            "n_iters": 2,
            "checkpoint_interval": 1,
            "logging_interval": 1,
            "save_iteration_checkpoints": False,
        },
    }
    sssd_ecg.train(config, "cpu")
    checkpoint = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=False)
    summary = json.loads((tmp_path / "training_complete.json").read_text())
    return checkpoint, summary, seen


def test_accumulation_preserves_mean_gradient_and_update_budget(tmp_path, monkeypatch):
    full, _, full_seen = _run_training(tmp_path / "full", monkeypatch, 8, 1)
    accumulated, summary, micro_seen = _run_training(tmp_path / "micro", monkeypatch, 1, 8)
    assert full_seen == [8, 8]
    assert micro_seen == [1] * 16
    assert sum(full_seen) == sum(micro_seen) == 16
    assert full["iteration"] == accumulated["iteration"] == 2
    for key, value in full["model_state_dict"].items():
        torch.testing.assert_close(value, accumulated["model_state_dict"][key])
    for state in accumulated["optimizer_state_dict"]["state"].values():
        assert state["step"].item() == 2
    assert summary["effective_batch_size"] == 8
    assert summary["gradient_accumulation_steps"] == 8
    assert summary["checkpoint_selection"] == "final_fixed_budget"
    assert not list((tmp_path / "micro").glob("iteration_*.pt"))


def test_nonfinite_loss_does_not_save_completed_training(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        _run_training(tmp_path, monkeypatch, 1, 8, nonfinite=True)
    assert not (tmp_path / "latest.pt").exists()
    assert not (tmp_path / "training_complete.json").exists()


@pytest.mark.parametrize("batch_size,accumulation", [(0, 1), (1, 0), (9, 1)])
def test_invalid_batch_configuration_fails_early(tmp_path, monkeypatch, batch_size, accumulation):
    with pytest.raises(ValueError):
        _run_training(tmp_path, monkeypatch, batch_size, accumulation)
