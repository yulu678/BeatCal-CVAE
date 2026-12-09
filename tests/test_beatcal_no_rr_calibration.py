import importlib.util
import os
from pathlib import Path

import torch

from af_pinn_gen.models import ConditionalVAEPINN
from af_pinn_gen.models.generator import AFPhysicsGenerator


def config(**kw):
    c = dict(z_morph=8, z_rhythm=4, condition_dim=5, hidden_dim=32, depth=1,
             fourier_features=4, num_fwave=3, output_mode="structured",
             baseline_mode="low_frequency", fwave_mode="centered",
             rhythm_mode="beatwise_rpeak_offset_calibrated_integrated",
             min_heart_hz=0.35, max_heart_hz=4.0)
    c.update(kw)
    return c


def inputs():
    t = (torch.arange(750) / 250.0).view(1, -1, 1).repeat(2, 1, 1)
    return t, torch.zeros(2, 8), torch.zeros(2, 4), torch.full((2, 5), 0.3)


def test_default_is_backward_compatible_and_adds_no_parameters():
    torch.manual_seed(42)
    a = ConditionalVAEPINN(config()).eval()
    b = ConditionalVAEPINN(config(rr_hard_calibration=True)).eval()
    c = ConditionalVAEPINN(config(rr_hard_calibration=False)).eval()
    b.load_state_dict(a.state_dict(), strict=True)
    c.load_state_dict(a.state_dict(), strict=True)
    assert list(a.state_dict()) == list(c.state_dict())
    t, zm, zr, cond = inputs()
    assert torch.equal(a.sample(t, cond, zm, zr)["ecg"], b.sample(t, cond, zm, zr)["ecg"])


def test_disabled_branch_never_calls_calibration_and_has_no_target_rescale():
    m = ConditionalVAEPINN(config(rr_hard_calibration=False)).eval()
    with torch.no_grad():
        m.generator.beat_innovation_head.weight.zero_()
        m.generator.beat_innovation_head.bias.fill_(0.2)
    def forbidden(*args, **kwargs):
        raise AssertionError("Calibration must not run")
    m.generator._calibrated_beat_intervals = forbidden
    t, zm, zr, cond = inputs()
    cond[0, :2] = torch.tensor([0.1, 0.1])
    cond[1, :2] = torch.tensor([0.9, 0.9])
    out = m.sample(t, cond, zm, zr)
    assert torch.allclose(out["beat_rr"], torch.full((2, 48), 0.2).exp())
    assert out["ecg"].shape == (2, 1, 750)
    assert out["beat_mask"].dtype == torch.bool


def test_disabled_branch_is_bounded_positive_and_differentiable():
    m = ConditionalVAEPINN(config(rr_hard_calibration=False)).eval()
    t, zm, zr, cond = inputs()
    t.requires_grad_(True)
    zr = torch.randn_like(zr) * 0.1
    out = m.sample(t, cond, zm, zr)
    rr = out["beat_rr"]
    assert rr.min() >= 0.25 - 1e-6 and rr.max() <= 1 / 0.35 + 1e-6
    (out["ecg"].square().mean() + rr.square().mean()).backward()
    grad = m.generator.beat_innovation_head.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_complete_phase_identity_and_dynamic_features_still_work():
    from af_pinn_gen.losses import beat_dynamic_features, time_derivative
    m = ConditionalVAEPINN(config(rr_hard_calibration=False)).eval()
    t, zm, zr, cond = inputs()
    t.requires_grad_(True)
    out = m.sample(t, cond, zm, zr)
    rate = time_derivative(out["phase"], t) / (2 * torch.pi)
    assert torch.allclose(rate, out["instantaneous_frequency"], atol=1e-5)
    features, pairs = beat_dynamic_features(out["beat_rr"], out["beat_mask"])
    assert pairs.min() >= 1
    assert all(torch.isfinite(v).all() for v in features.values())


def test_full_branch_equals_original_implementation():
    original = os.environ.get("BEATCAL_ORIGINAL_GENERATOR")
    if not original:
        import pytest
        pytest.skip("Original source path not supplied; default-on identity checked separately")
    spec = importlib.util.spec_from_file_location("original_beatcal_generator", original)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(42)
    old = module.AFPhysicsGenerator(**config()).eval()
    new = AFPhysicsGenerator(**config()).eval()
    new.load_state_dict(old.state_dict(), strict=True)
    t, zm, zr, cond = inputs()
    a, b = old(t, zm, zr, cond), new(t, zm, zr, cond)
    for name in ("ecg", "beat_rr", "phase", "beat_mask"):
        assert torch.equal(a[name], b[name]), name


def test_training_loss_remains_finite_with_all_dynamic_and_phase_terms():
    from af_pinn_gen.losses import LossComputer
    model = ConditionalVAEPINN(config(rr_hard_calibration=False))
    t, _, _, cond = inputs()
    t.requires_grad_(True)
    signal = torch.randn(2, 1, 750) * 0.1
    output = model(signal, t, cond)
    batch = dict(signal=signal, time=t, condition=cond, fwave=torch.zeros_like(signal),
                 rhythm_target=torch.tensor([[30., 0.2, 0.1, 30., 3., 2., 1.]]).repeat(2, 1))
    loss = LossComputer(dict(waveform_l1=1., mrstft=0.5, kl=0.003,
                            phase_ode=0.01, fwave_ode=0.01, rhythm_condition=0.05,
                            fwave_condition=0.02, fwave_supervision=0.2, baseline_smooth=0.01,
                            rhythm_rmssd=0.1, rhythm_pnn50=0.05, rhythm_lag1=0.2,
                            rhythm_delta_std=0.1, stft_fft_sizes=[64, 128]))
    total, _ = loss(output, batch, model.generator, epoch=20, compute_physics=True)
    assert torch.isfinite(total)
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
