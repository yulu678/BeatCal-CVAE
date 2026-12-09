import math

import pytest


torch = pytest.importorskip("torch")

from af_pinn_gen.losses import (
    batch_spectral_moment_loss,
    conditioned_spectral_moment_loss,
    frequency_band_rms,
    qrs_anchor_consistency_loss,
)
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
        "waveform_refiner_channels": 16,
        "waveform_refiner_depth": 2,
        "waveform_refiner_max_amplitude": 0.025,
        "waveform_refiner_qrs_protection_width_cycles": 0.12,
        "waveform_refiner_qrs_protection_strength": 1.0,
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
    return time, condition, torch.randn(batch, 8), torch.randn(batch, 8)


def test_phase_gate_matches_circular_smoothstep_and_bounds_residual():
    model = ConditionalVAEPINN(_config())
    with torch.no_grad():
        model.generator.waveform_refiner.output_projection.bias.fill_(3.0)
    output = model.sample(*_inputs())
    phase = output["phase"].transpose(1, 2)
    distance = torch.abs(torch.atan2(torch.sin(phase), torch.cos(phase))) / (
        2.0 * math.pi
    )
    normalized = torch.clamp(distance / 0.12, 0.0, 1.0)
    expected_gate = normalized.square() * (3.0 - 2.0 * normalized)

    assert torch.allclose(output["refiner_gate"], expected_gate, atol=1e-6)
    assert torch.min(output["refiner_gate"]) < 0.25
    assert torch.max(torch.abs(output["neural_residual"])) <= 0.025 + 1e-7
    raw_level = 0.025 * math.tanh(3.0)
    assert torch.allclose(
        torch.abs(output["neural_residual"]),
        raw_level * output["refiner_gate"],
        atol=1e-6,
    )


def test_conditioned_spectral_loss_detects_batch_permutation():
    time = torch.arange(250, dtype=torch.float32) / 250.0
    target = torch.stack(
        [
            torch.sin(2.0 * math.pi * 4.0 * time),
            torch.sin(2.0 * math.pi * 10.0 * time),
        ]
    ).unsqueeze(1)
    estimate = target.flip(0).clone().requires_grad_(True)

    marginal = batch_spectral_moment_loss(estimate, target)
    conditioned = conditioned_spectral_moment_loss(estimate, target)
    assert marginal < 1e-6
    assert conditioned > 0.05
    conditioned.backward()
    assert estimate.grad is not None
    assert torch.all(torch.isfinite(estimate.grad))


def test_fwave_band_penalty_selects_three_to_twelve_hz():
    time = torch.arange(500, dtype=torch.float32) / 250.0
    in_band = torch.sin(2.0 * math.pi * 6.0 * time).view(1, 1, -1)
    out_of_band = torch.sin(2.0 * math.pi * 30.0 * time).view(1, 1, -1)
    assert frequency_band_rms(in_band, 250.0, 3.0, 12.0) > 0.6
    # The helper adds 1e-8 before sqrt for stable gradients, so a perfectly
    # rejected band has a numerical floor of approximately 1e-4.
    assert frequency_band_rms(out_of_band, 250.0, 3.0, 12.0) <= 1.01e-4


def test_qrs_anchor_loss_is_zero_without_refinement():
    structured = torch.randn(2, 1, 256)
    gate = torch.ones_like(structured)
    loss = qrs_anchor_consistency_loss(
        structured, structured, gate, baseline_window_samples=51
    )
    assert loss < 1e-7
