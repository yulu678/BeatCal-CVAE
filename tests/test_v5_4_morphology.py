import pytest

torch = pytest.importorskip("torch")

from af_pinn_gen.losses import (
    LossComputer,
    extreme_amplitude_span,
    qrs_prominence_proxy,
    qrs_quantile_loss,
)
from af_pinn_gen.models import ConditionalVAEPINN
from af_pinn_gen.generate import _apply_global_lead_polarity
from af_pinn_gen.train import _configure_trainable_parameters


def _config(**overrides):
    config = {
        "z_morph": 8,
        "z_rhythm": 8,
        "condition_dim": 5,
        "hidden_dim": 32,
        "depth": 2,
        "fourier_features": 4,
        "num_fwave": 3,
        "output_mode": "structured",
        "baseline_mode": "low_frequency",
        "fwave_mode": "centered",
        "rhythm_mode": "beatwise_rpeak_offset_calibrated_integrated",
        "max_rhythm_beats": 24,
        "min_heart_hz": 0.35,
        "max_heart_hz": 4.0,
    }
    config.update(overrides)
    return config


def test_morphology_adapter_preserves_schedule_and_qrst_geometry():
    torch.manual_seed(7)
    base = ConditionalVAEPINN(_config())
    tuned = ConditionalVAEPINN(
        _config(
            ventricular_gain_max=4.0,
            ventricular_fwave_ratio_floor=2.0,
            ventricular_ratio_calibration_max_gain=6.0,
            fwave_amplitude_modulation_depth=0.12,
            fwave_frequency_modulation_hz=0.15,
        )
    )
    source = base.state_dict()
    target = tuned.state_dict()
    compatible = {
        name: value
        for name, value in source.items()
        if name in target and target[name].shape == value.shape
    }
    tuned.load_state_dict(compatible, strict=False)

    batch, length, fs = 3, 500, 50.0
    condition = torch.tensor(
        [[0.35, 0.30, 0.35, 0.50, 0.05]] * batch,
        dtype=torch.float32,
    )
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(
        batch, 1, 1
    )
    z_morph = torch.randn(batch, base.z_morph)
    z_rhythm = torch.randn(batch, base.z_rhythm)
    base_output = base.sample(time, condition, z_morph, z_rhythm)
    tuned_output = tuned.sample(time, condition, z_morph, z_rhythm)

    assert torch.equal(base_output["beat_mask"], tuned_output["beat_mask"])
    assert torch.allclose(base_output["beat_rr"], tuned_output["beat_rr"], atol=0.0)
    assert torch.allclose(base_output["phase"], tuned_output["phase"], atol=0.0)
    restored_template = (
        tuned_output["ventricular"] / tuned_output["ventricular_gain"]
    )
    assert torch.allclose(
        restored_template, base_output["ventricular"], atol=1e-6, rtol=1e-5
    )
    ventricular_span = (
        tuned_output["ventricular"].amax(dim=-1)
        - tuned_output["ventricular"].amin(dim=-1)
    )
    fwave_span = (
        tuned_output["fwave"].amax(dim=-1)
        - tuned_output["fwave"].amin(dim=-1)
    )
    ratio = ventricular_span / fwave_span.clamp_min(1e-6)
    assert torch.all(ratio >= 2.0 - 1e-4)
    assert torch.all(torch.std(tuned_output["fwave_frequency"], dim=1) > 0.0)


def test_qrs_and_extreme_metrics_reward_sparse_deflections():
    smooth = torch.zeros(2, 1, 501)
    smooth[:, :, :] = 0.02 * torch.sin(torch.linspace(0, 20, 501))
    qrs = smooth.clone()
    qrs[:, :, 100::100] += 1.0
    assert torch.all(qrs_prominence_proxy(qrs) > qrs_prominence_proxy(smooth))
    assert torch.all(extreme_amplitude_span(qrs) > extreme_amplitude_span(smooth))


def test_adapter_only_configuration_freezes_every_existing_parameter():
    model = ConditionalVAEPINN(
        _config(
            ventricular_gain_max=4.0,
            fwave_amplitude_modulation_depth=0.12,
            fwave_frequency_modulation_hz=0.15,
        )
    )
    parameters, trainable, frozen = _configure_trainable_parameters(
        model,
        {
            "trainable_parameter_prefixes": [
                "generator.ventricular_gain_parameters",
                "generator.fwave_modulation_parameters",
            ]
        },
    )
    assert len(parameters) == 4
    assert set(trainable) == {
        "generator.ventricular_gain_parameters.weight",
        "generator.ventricular_gain_parameters.bias",
        "generator.fwave_modulation_parameters.weight",
        "generator.fwave_modulation_parameters.bias",
    }
    assert frozen
    assert all(not name.startswith("generator.beat_") for name in trainable)


def test_v5_4_1_adds_only_bounded_gain_and_binary_polarity():
    torch.manual_seed(11)
    v54 = ConditionalVAEPINN(
        _config(
            ventricular_gain_max=4.0,
            ventricular_fwave_ratio_floor=2.0,
            ventricular_ratio_calibration_max_gain=6.0,
            fwave_amplitude_modulation_depth=0.12,
            fwave_frequency_modulation_hz=0.15,
        )
    )
    v541 = ConditionalVAEPINN(
        _config(
            ventricular_gain_max=4.0,
            ventricular_correction_gain_max=2.5,
            ventricular_polarity_mode="learned",
            ventricular_fwave_ratio_floor=2.0,
            ventricular_ratio_calibration_max_gain=6.0,
            fwave_amplitude_modulation_depth=0.12,
            fwave_frequency_modulation_hz=0.15,
        )
    )
    source = v54.state_dict()
    target = v541.state_dict()
    compatible = {
        name: value
        for name, value in source.items()
        if name in target and target[name].shape == value.shape
    }
    v541.load_state_dict(compatible, strict=False)

    batch, length, fs = 4, 500, 50.0
    condition = torch.tensor(
        [[0.35, 0.30, 0.35, 0.50, 0.05]] * batch,
        dtype=torch.float32,
    )
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(
        batch, 1, 1
    )
    z_morph = torch.randn(batch, v54.z_morph)
    z_rhythm = torch.randn(batch, v54.z_rhythm)
    old = v54.sample(time, condition, z_morph, z_rhythm)
    new = v541.sample(time, condition, z_morph, z_rhythm)

    assert torch.equal(old["beat_mask"], new["beat_mask"])
    assert torch.allclose(old["beat_rr"], new["beat_rr"], atol=0.0)
    assert torch.allclose(old["phase"], new["phase"], atol=0.0)
    assert torch.all(new["ventricular_polarity"].abs() == 1.0)
    correction = new["ventricular_gain"] / old["ventricular_gain"]
    assert torch.all(correction >= 1.0)
    assert torch.all(correction <= 2.5)


def test_v5_4_1_configuration_trains_only_new_qrs_heads():
    model = ConditionalVAEPINN(
        _config(
            ventricular_gain_max=4.0,
            ventricular_correction_gain_max=2.5,
            ventricular_polarity_mode="learned",
            fwave_amplitude_modulation_depth=0.12,
            fwave_frequency_modulation_hz=0.15,
        )
    )
    parameters, trainable, frozen = _configure_trainable_parameters(
        model,
        {
            "trainable_parameter_prefixes": [
                "generator.ventricular_correction_gain_parameters",
                "generator.ventricular_polarity_parameters",
            ]
        },
    )
    assert len(parameters) == 4
    assert set(trainable) == {
        "generator.ventricular_correction_gain_parameters.weight",
        "generator.ventricular_correction_gain_parameters.bias",
        "generator.ventricular_polarity_parameters.weight",
        "generator.ventricular_polarity_parameters.bias",
    }
    assert frozen
    assert all("beat_" not in name for name in trainable)
    assert all("phase" not in name for name in trainable)


def test_qrs_quantile_and_polarity_targets_produce_gradients():
    predicted = torch.tensor([0.05, 0.10, 0.20, 0.40], requires_grad=True)
    target = torch.tensor([0.10, 0.20, 0.40, 0.80])
    quantile = qrs_quantile_loss(predicted, target, scale=0.20)
    quantile.backward()
    assert quantile.item() > 0.0
    assert predicted.grad is not None
    assert torch.any(predicted.grad != 0.0)

    loss = LossComputer(
        {
            "waveform_l1": 0.0,
            "mrstft": 0.0,
            "qrs_prominence": 1.0,
            "qrs_prominence_quantiles": 1.0,
            "qrs_polarity": 1.0,
            "use_qrs_morphology_targets": True,
            "amplitude_scale_mv": 5.0,
            "morphology_loss_scale": 0.2,
        }
    )
    assert loss.weights(0)["qrs_polarity"] == 1.0


def test_hard_qrs_calibration_preserves_rhythm_and_bounds_gain():
    torch.manual_seed(23)
    base_config = _config(
        ventricular_gain_max=4.0,
        ventricular_fwave_ratio_floor=2.0,
        ventricular_ratio_calibration_max_gain=6.0,
    )
    base = ConditionalVAEPINN(base_config)
    calibrated = ConditionalVAEPINN(
        {
            **base_config,
            "hard_qrs_calibration_condition_knots_mv": [0.2, 1.0, 3.0],
            "hard_qrs_calibration_target_knots_mv": [0.25, 0.75, 1.50],
            "hard_qrs_calibration_scale_mv": 5.0,
            "hard_qrs_calibration_min_gain": 0.5,
            "hard_qrs_calibration_max_gain": 3.0,
            "hard_qrs_calibration_baseline_window": 51,
        }
    )
    calibrated.load_state_dict(base.state_dict(), strict=True)

    batch, length, fs = 4, 500, 50.0
    condition = torch.tensor(
        [[0.35, 0.30, 0.35, 0.05, 0.05]] * batch,
        dtype=torch.float32,
    )
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(
        batch, 1, 1
    )
    z_morph = torch.randn(batch, base.z_morph)
    z_rhythm = torch.randn(batch, base.z_rhythm)
    old = base.sample(time, condition, z_morph, z_rhythm)
    new = calibrated.sample(time, condition, z_morph, z_rhythm)

    assert torch.equal(old["beat_mask"], new["beat_mask"])
    assert torch.allclose(old["beat_rr"], new["beat_rr"], atol=0.0)
    assert torch.allclose(old["phase"], new["phase"], atol=0.0)
    assert torch.all(new["hard_qrs_gain"] >= 0.5)
    assert torch.all(new["hard_qrs_gain"] <= 3.0)
    assert torch.all(new["target_qrs_prominence_mv"] > 0.0)


def test_global_lead_polarity_flips_every_component_together():
    z_morph = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    output = {
        key: torch.ones(2, 1, 8)
        for key in ("ecg", "ventricular", "fwave", "baseline", "noise")
    }
    output["ventricular_polarity"] = torch.ones(2, 1, 1)
    polarity = _apply_global_lead_polarity(
        output, z_morph, "symmetric_latent"
    )
    assert torch.equal(polarity.reshape(-1), torch.tensor([1.0, -1.0]))
    for key in ("ecg", "ventricular", "fwave", "baseline", "noise"):
        assert torch.all(output[key][0] == 1.0)
        assert torch.all(output[key][1] == -1.0)
    assert torch.equal(
        output["ventricular_polarity"].reshape(-1),
        torch.tensor([1.0, -1.0]),
    )
