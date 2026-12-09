import pytest

torch = pytest.importorskip("torch")

from af_pinn_gen.losses import time_derivative
from af_pinn_gen.models import ConditionalVAEPINN


def _model_config(output_mode="structured", num_fwave=3, **overrides):
    config = {
        "z_morph": 8,
        "z_rhythm": 4,
        "condition_dim": 5,
        "hidden_dim": 32,
        "depth": 2,
        "fourier_features": 4,
        "num_fwave": num_fwave,
        "output_mode": output_mode,
    }
    config.update(overrides)
    return config


@pytest.mark.parametrize("output_mode", ["structured", "free"])
def test_forward_and_unconditional_sample_shapes(output_mode):
    batch, length = 2, 128
    model = ConditionalVAEPINN(_model_config(output_mode))
    signal = torch.randn(batch, 1, length)
    condition = torch.rand(batch, 5)
    time = (torch.arange(length).float() / 250.0).view(1, length, 1).repeat(batch, 1, 1)
    time.requires_grad_(True)
    output = model(signal, time, condition)
    assert output["ecg"].shape == (batch, 1, length)
    assert output["phase"].shape == (batch, length, 1)
    assert output["fwave_phase"].shape == (batch, length, 3)
    derivative = time_derivative(output["phase"], time)
    assert derivative.shape == time.shape


def test_no_fwave_ablation_shape():
    model = ConditionalVAEPINN(_model_config(num_fwave=0))
    condition = torch.rand(2, 5)
    time = (torch.arange(64).float() / 250.0).view(1, 64, 1).repeat(2, 1, 1)
    output = model.sample(time, condition)
    assert output["fwave"].shape == (2, 1, 64)
    assert output["fwave_phase"].shape[-1] == 0


def test_v2_baseline_is_smooth_and_fwave_center_matches_condition():
    batch, length, fs = 2, 750, 250.0
    model = ConditionalVAEPINN(
        _model_config(
            baseline_mode="low_frequency",
            fwave_mode="centered",
            rhythm_smoothing_kernel=101,
        )
    )
    condition = torch.tensor(
        [
            [0.4, 0.2, (6.0 - 3.0) / 9.0, 0.2, 0.1],
            [0.4, 0.2, (9.0 - 3.0) / 9.0, 0.2, 0.1],
        ]
    )
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(batch, 1, 1)
    output = model.sample(time, condition)

    maximum_baseline_step = torch.diff(output["baseline"], dim=-1).abs().max()
    assert maximum_baseline_step < 0.001

    central_frequency = output["fwave_frequency"][:, :, 1]
    expected = torch.tensor([6.0, 9.0]).unsqueeze(1).expand_as(central_frequency)
    assert torch.allclose(central_frequency, expected, atol=1e-6)


def test_integrated_rhythm_hard_satisfies_phase_ode():
    batch, length, fs = 2, 256, 250.0
    model = ConditionalVAEPINN(
        _model_config(
            rhythm_mode="integrated",
            rhythm_smoothing_kernel=51,
        )
    )
    condition = torch.rand(batch, 5)
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(batch, 1, 1)
    output = model.sample(time, condition)

    phase_steps = torch.diff(output["phase"], dim=1)
    average_frequency = 0.5 * (
        output["instantaneous_frequency"][:, 1:]
        + output["instantaneous_frequency"][:, :-1]
    )
    expected_steps = 2.0 * torch.pi * average_frequency / fs
    assert torch.all(phase_steps > 0)
    assert torch.allclose(phase_steps, expected_steps, atol=5e-6, rtol=1e-5)


def test_calibrated_rhythm_matches_mean_hr_and_rr_cv():
    batch, length, fs = 2, 1000, 250.0
    model = ConditionalVAEPINN(
        _model_config(
            rhythm_mode="calibrated_integrated",
            rhythm_smoothing_kernel=101,
            min_heart_hz=0.35,
            max_heart_hz=5.0,
        )
    )
    # Explicitly reproduce a collapsed rhythm head.  The deterministic carrier
    # must still make non-zero requested RR variability possible.
    torch.nn.init.zeros_(model.generator.frequency_delta.weight)
    torch.nn.init.zeros_(model.generator.frequency_delta.bias)
    target_hr = torch.tensor([70.0, 120.0])
    target_cv = torch.tensor([0.10, 0.35])
    condition = torch.rand(batch, 5)
    condition[:, 0] = (target_hr - 35.0) / (220.0 - 35.0)
    condition[:, 1] = target_cv / 0.60
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(batch, 1, 1)
    output = model.sample(time, condition)

    frequency = output["instantaneous_frequency"].squeeze(-1)
    measured_hr = frequency.mean(dim=1) * 60.0
    period = frequency.reciprocal()
    measured_cv = period.std(dim=1, unbiased=False) / period.mean(dim=1)
    assert torch.allclose(measured_hr, target_hr, atol=0.2)
    assert torch.allclose(measured_cv, target_cv, atol=0.015)


def test_beatwise_rhythm_is_monotonic_and_variable():
    batch, length, fs = 3, 500, 50.0
    model = ConditionalVAEPINN(
        _model_config(
            z_rhythm=8,
            rhythm_mode="beatwise_calibrated_integrated",
            rhythm_smoothing_kernel=1,
            max_rhythm_beats=24,
            baseline_mode="low_frequency",
            fwave_mode="centered",
            min_heart_hz=0.35,
            max_heart_hz=5.0,
        )
    )
    condition = torch.tensor(
        [[0.30, 0.20, 0.35, 0.20, 0.05]] * batch,
        dtype=torch.float32,
    )
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(batch, 1, 1)
    output = model.sample(time, condition)
    assert output["beat_rr"].shape == (batch, 24)
    assert output["beat_mask"].dtype == torch.bool
    assert torch.all(output["phase"][:, 1:] > output["phase"][:, :-1])
    active = output["beat_rr"][0, output["beat_mask"][0]]
    assert active.numel() >= 3
    assert torch.std(active) > 0
    output["ecg"].mean().backward()
    assert model.generator.beat_innovation_head.weight.grad is not None


def test_rpeak_anchored_beatwise_phase_starts_at_r_event():
    batch, length, fs = 2, 500, 50.0
    model = ConditionalVAEPINN(
        _model_config(
            z_rhythm=8,
            rhythm_mode="beatwise_rpeak_calibrated_integrated",
            rhythm_smoothing_kernel=1,
            max_rhythm_beats=24,
            baseline_mode="low_frequency",
            fwave_mode="centered",
            min_heart_hz=0.35,
            max_heart_hz=4.0,
        )
    )
    condition = torch.tensor(
        [[0.30, 0.20, 0.35, 0.20, 0.05]] * batch,
        dtype=torch.float32,
    )
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(batch, 1, 1)
    output = model.sample(time, condition)

    assert torch.allclose(output["phase"][:, 0], torch.zeros_like(output["phase"][:, 0]))
    assert torch.all(output["phase"][:, 1:] > output["phase"][:, :-1])
    output["ecg"].mean().backward()
    assert model.generator.beat_innovation_head.weight.grad is not None


def test_rpeak_offset_mode_randomizes_crop_without_mixing_rr():
    batch, length, fs = 3, 500, 50.0
    model = ConditionalVAEPINN(
        _model_config(
            z_rhythm=8,
            rhythm_mode="beatwise_rpeak_offset_calibrated_integrated",
            rhythm_smoothing_kernel=1,
            max_rhythm_beats=24,
            baseline_mode="low_frequency",
            fwave_mode="centered",
            min_heart_hz=0.35,
            max_heart_hz=4.0,
        )
    )
    condition = torch.tensor(
        [[0.30, 0.20, 0.35, 0.20, 0.05]] * batch,
        dtype=torch.float32,
    )
    time = (torch.arange(length).float() / fs).view(1, length, 1).repeat(batch, 1, 1)
    z_morph = torch.randn(batch, model.z_morph)
    z_rhythm = torch.randn(batch, model.z_rhythm)
    z_rhythm[:, 0] = torch.tensor([-2.0, 0.0, 2.0])
    output = model.sample(time, condition, z_morph, z_rhythm)

    first_rr = output["beat_rr"][:, :1]
    delay = output["beat_start_delay"]
    assert torch.all(delay >= 0.0)
    assert torch.all(delay < first_rr)
    fraction = delay / first_rr
    assert fraction[0] < fraction[1] < fraction[2]
    assert torch.all(output["phase"][:, 0] <= 0.0)
    assert torch.any(output["phase"][:, 0] < -1e-4)
    assert torch.all(output["phase"][:, 1:] > output["phase"][:, :-1])
    output["ecg"].mean().backward()
    assert model.generator.beat_innovation_head.weight.grad is not None

