import pytest


torch = pytest.importorskip("torch")

from af_pinn_gen.losses import batch_spectral_moment_loss
from af_pinn_gen.models import ConditionalVAEPINN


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


def _inputs(batch=2, length=500, fs=50.0):
    condition = torch.tensor(
        [[0.30, 0.25, 0.35, 0.20, 0.05]] * batch,
        dtype=torch.float32,
    )
    time = (
        torch.arange(length).float() / fs
    ).view(1, length, 1).repeat(batch, 1, 1)
    z_morph = torch.randn(batch, 8)
    z_rhythm = torch.randn(batch, 8)
    return time, condition, z_morph, z_rhythm


def test_zero_initialized_refiner_preserves_v53_output_and_rhythm():
    torch.manual_seed(7)
    base = ConditionalVAEPINN(_config())
    refined = ConditionalVAEPINN(
        _config(
            waveform_refiner_channels=16,
            waveform_refiner_depth=3,
            waveform_refiner_max_amplitude=0.05,
        )
    )
    refined.load_state_dict(base.state_dict(), strict=False)
    time, condition, z_morph, z_rhythm = _inputs()

    base_output = base.sample(time, condition, z_morph, z_rhythm)
    refined_output = refined.sample(time, condition, z_morph, z_rhythm)

    assert torch.equal(base_output["beat_rr"], refined_output["beat_rr"])
    assert torch.equal(base_output["beat_mask"], refined_output["beat_mask"])
    assert torch.equal(base_output["phase"], refined_output["phase"])
    assert torch.allclose(base_output["ecg"], refined_output["ecg"], atol=1e-7)
    assert torch.count_nonzero(refined_output["neural_residual"]) == 0


def test_refiner_is_bounded_and_receives_gradients():
    model = ConditionalVAEPINN(
        _config(
            waveform_refiner_channels=16,
            waveform_refiner_depth=3,
            waveform_refiner_max_amplitude=0.05,
        )
    )
    with torch.no_grad():
        model.generator.waveform_refiner.output_projection.bias.fill_(3.0)
    time, condition, z_morph, z_rhythm = _inputs()
    output = model.sample(time, condition, z_morph, z_rhythm)

    assert torch.max(torch.abs(output["neural_residual"])) <= 0.05 + 1e-7
    output["ecg"].square().mean().backward()
    gradient = model.generator.waveform_refiner.output_projection.weight.grad
    assert gradient is not None
    assert torch.all(torch.isfinite(gradient))


def test_batch_spectral_moment_loss_is_differentiable():
    estimate = torch.randn(4, 1, 256, requires_grad=True)
    target = torch.randn(4, 1, 256)
    loss = batch_spectral_moment_loss(estimate, target)
    loss.backward()
    assert loss.ndim == 0
    assert estimate.grad is not None
    assert torch.all(torch.isfinite(estimate.grad))

