from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from af_pinn_gen.lite_baselines.data import Windows, check_record_overlap
from af_pinn_gen.lite_baselines.engine import (configure_threads, generation, make_optimizers,
                                   seed_all, train_update, training)
from af_pinn_gen.lite_baselines.models import ROOT, build_models


@pytest.fixture
def settings():
    project_root = Path(__file__).resolve().parents[1]
    values = json.loads((project_root / "configs/server_lite_baselines.json").read_text())["server_lite"]
    configure_threads(values)
    values["validation_samples"] = 2
    values["diffusion_steps"] = 4  # Implementation fixtures only, not the formal 200-step protocol.
    for name in ("cvae", "wgan_gp", "pulse2pulse", "sssd_ecg"):
        values[name].update(micro_batch=1, accumulation=2, epochs=1, steps_per_epoch=1)
        if name in ("wgan_gp", "pulse2pulse"):
            values[name]["critic_steps"] = 1
    return values


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "training_data"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"target_fs": 250, "amplitude_scale_mv": 5,
                                                   "record_level_split": True}))
    rng = np.random.default_rng(10)
    for split, count in (("train", 4), ("val", 2)):
        directory = root / split
        directory.mkdir()
        np.save(directory / "signals.npy", rng.normal(0, 0.1, (count, 2500)).astype(np.float32))
        np.save(directory / "conditions.npy", rng.uniform(0.2, 0.8, (count, 5)).astype(np.float32))
        (directory / "meta.jsonl").write_text("\n".join(json.dumps({"record": split + str(i)})
                                                        for i in range(count)))
    return root


def arguments(dataset, output):
    return SimpleNamespace(data_root=dataset, output_root=output, seed=42, resume=False,
                           checkpoint=None, protocol="train-prior", condition_root=None,
                           num_samples=2, sample_batch_size=1, overwrite_generated=False)


@pytest.mark.parametrize("name", ["cvae", "wgan_gp", "pulse2pulse", "sssd_ecg"])
def test_training_checkpoint_and_generation_roundtrip(name, settings, dataset, tmp_path):
    args = arguments(dataset, tmp_path / "results")
    training(name, settings, "server_lite", args, torch.device("cpu"))
    directory = args.output_root / name / "seed_42"
    assert (directory / "latest.pt").exists() and (directory / "best.pt").exists()
    completion = json.loads((directory / "training_complete.json").read_text())
    assert completion["completed_epochs"] == 1 and completion["seed"] == 42
    assert completion["generation_checkpoint"] == ("latest.pt" if name == "sssd_ecg" else "best.pt")
    generation(name, settings, "server_lite", args, torch.device("cpu"))
    with np.load(directory / "generated_train_prior.npz", allow_pickle=False) as result:
        assert result["signals"].shape == (2, 2500) and np.isfinite(result["signals"]).all()
        assert "Lite" in str(result["model_name"])
        assert float(result["amplitude_scale_mv"]) == 5
        if name in ("cvae", "wgan_gp"):
            assert result["conditions_physical"].shape == (2, 5)
            assert str(result["condition_split"]) == "train"
        else:
            assert "conditions_physical" not in result.files
            assert str(result["conditioning"]) == "unconditional_af"


@pytest.mark.parametrize("name", ["cvae", "sssd_ecg"])
def test_completed_epoch_resume_matches_uninterrupted_run(name, settings, dataset, tmp_path):
    full = copy.deepcopy(settings)
    full[name]["epochs"] = 2
    args_full = arguments(dataset, tmp_path / "full")
    training(name, full, "server_lite", args_full, torch.device("cpu"))
    args_resume = arguments(dataset, tmp_path / "resumed")
    training(name, settings, "server_lite", args_resume, torch.device("cpu"))
    args_resume.resume = True
    training(name, full, "server_lite", args_resume, torch.device("cpu"))
    a = torch.load(args_full.output_root / name / "seed_42/latest.pt", weights_only=False)
    b = torch.load(args_resume.output_root / name / "seed_42/latest.pt", weights_only=False)
    assert a["step"] == b["step"] == 2
    for key, value in a["models"]["model"].items():
        assert torch.equal(value, b["models"]["model"][key]), key


def test_sssd_backpropagates_through_official_s4(settings):
    seed_all(42)
    models = build_models("sssd_ecg", settings)
    optimizers = make_optimizers("sssd_ecg", models, 2e-4)
    batch = [(torch.randn(1, 1, 2500), torch.rand(1, 5))]
    for step in (1, 2):
        train_update("sssd_ecg", models, optimizers, batch, settings, torch.device("cpu"), step, 1)
    gradients = [p.grad for name, p in models["model"].named_parameters()
                 if ".s4_layer.kernel" in name and p.grad is not None]
    assert gradients and any(torch.count_nonzero(g) for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)


def test_record_overlap_is_rejected(dataset):
    (dataset / "val/meta.jsonl").write_text(json.dumps({"record": "train0"}))
    with pytest.raises(ValueError, match="leakage"):
        check_record_overlap(dataset)


def test_wrong_shape_and_missing_training_data_are_rejected(settings, dataset):
    np.save(dataset / "train/signals.npy", np.zeros((4, 5000), dtype=np.float32))
    with pytest.raises(ValueError, match="2500"):
        Windows(dataset, "train", settings, True)
    with pytest.raises(FileNotFoundError):
        Windows(dataset, "external", settings, False)


def test_ecgsyn_does_not_need_training_weights(settings, dataset, tmp_path):
    args = arguments(dataset, tmp_path / "ecgsyn")
    generation("ecgsyn", settings, "server_lite", args, torch.device("cpu"))
    with np.load(args.output_root / "ecgsyn/seed_42/generated_train_prior.npz") as result:
        assert result["signals"].shape == (2, 2500)
        assert result["conditions_physical"].shape == (2, 5)


def test_existing_archive_is_rejected_before_expensive_generation(settings, dataset, tmp_path):
    args = arguments(dataset, tmp_path / "existing")
    directory = args.output_root / "sssd_ecg/seed_42"
    directory.mkdir(parents=True)
    path = directory / "generated_train_prior.npz"
    path.write_bytes(b"preserve this existing result")
    with pytest.raises(FileExistsError):
        generation("sssd_ecg", settings, "server_lite", args, torch.device("cpu"))
    assert path.read_bytes() == b"preserve this existing result"


def test_matched_conditional_models_use_identical_target_rows(settings, dataset, tmp_path):
    args = arguments(dataset, tmp_path / "matched")
    training("cvae", settings, "server_lite", args, torch.device("cpu"))
    external = tmp_path / "afdb/external"
    external.mkdir(parents=True)
    np.save(external / "conditions.npy", np.linspace(0.1, 0.9, 40, dtype=np.float32).reshape(8, 5))
    args.condition_root = external.parent
    args.protocol = "matched"
    generation("cvae", settings, "server_lite", args, torch.device("cpu"))
    generation("ecgsyn", settings, "server_lite", args, torch.device("cpu"))
    with np.load(args.output_root / "cvae/seed_42/generated_afdb_matched.npz") as a:
        with np.load(args.output_root / "ecgsyn/seed_42/generated_afdb_matched.npz") as b:
            assert np.array_equal(a["condition_indices"], b["condition_indices"])
            assert np.array_equal(a["conditions_physical"], b["conditions_physical"])
