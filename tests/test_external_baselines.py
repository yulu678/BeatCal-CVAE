from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from af_pinn_gen.config import load_yaml
from af_pinn_gen.external_baselines.common import (
    ExternalSignalDataset,
    load_dataset_metadata,
    save_unconditional_archive,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_external_signal_dataset_and_metadata(tmp_path: Path) -> None:
    split = tmp_path / "train"
    split.mkdir(parents=True)
    signals = np.arange(24, dtype=np.float32).reshape(3, 8)
    np.save(split / "signals.npy", signals)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"target_fs": 250, "amplitude_scale_mv": 5.0}),
        encoding="utf-8",
    )

    dataset = ExternalSignalDataset(tmp_path, "train", expected_length=8)
    assert len(dataset) == 3
    assert tuple(dataset[1].shape) == (1, 8)
    assert np.array_equal(dataset[1].numpy()[0], signals[1])
    assert load_dataset_metadata(tmp_path) == {
        "fs": 250.0,
        "amplitude_scale_mv": 5.0,
    }


def test_unconditional_archive_omits_condition_targets(tmp_path: Path) -> None:
    output = tmp_path / "generated.npz"
    signals = np.zeros((4, 1, 16), dtype=np.float32)
    save_unconditional_archive(
        output,
        signals,
        fs=250,
        amplitude_scale_mv=5.0,
        model_name="external-test",
        official_repo="https://example.test/model",
        revision="abc123",
        seed=42,
    )
    with np.load(output) as archive:
        assert archive["signals"].shape == (4, 16)
        assert "conditions_physical" not in archive.files
        assert str(archive["conditioning"]) == "unconditional_af"


def test_external_configs_preserve_published_model_families() -> None:
    pulse = load_yaml(PROJECT_ROOT / "configs" / "external_pulse2pulse.yaml")
    sssd = load_yaml(PROJECT_ROOT / "configs" / "external_sssd_ecg.yaml")
    assert pulse["model"]["num_channels"] == 1
    assert pulse["model"]["model_size"] == 50
    assert pulse["train"]["epochs"] == 200
    assert pulse["data"]["validation_split"] == "val"
    assert pulse["train"]["validation_interval"] == 10
    assert pulse["train"]["early_stopping_patience"] == 40
    assert pulse["train"]["save_epoch_checkpoints"] is False
    assert sssd["model"]["in_channels"] == 1
    assert sssd["model"]["out_channels"] == 1
    assert sssd["model"]["label_embed_classes"] == 0
    assert sssd["diffusion"]["T"] == 200
    assert sssd["train"]["n_iters"] == 100000
    assert sssd["train"]["batch_size"] * sssd["train"]["gradient_accumulation_steps"] == 8

