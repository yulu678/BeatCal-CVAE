from __future__ import annotations

import numpy as np
import torch

from af_pinn_gen.baselines import (
    ConditionalWGANCritic,
    ConditionalWGANGenerator,
    generate_af_ecgsyn,
    gradient_penalty,
)


def test_condition_matched_ecgsyn_is_finite() -> None:
    signals = generate_af_ecgsyn(
        3,
        fs=100.0,
        duration_seconds=2.0,
        mean_hr=np.asarray([70.0, 90.0, 110.0]),
        rr_cv=np.asarray([0.10, 0.20, 0.30]),
        fwave_hz=np.asarray([4.0, 6.0, 8.0]),
        amplitude_mv=np.asarray([0.5, 1.0, 1.5]),
        noise_mv=np.asarray([0.01, 0.02, 0.03]),
        seed=7,
    )
    assert signals.shape == (3, 200)
    assert np.isfinite(signals).all()


def test_wgan_shapes_and_gradient_penalty() -> None:
    generator = ConditionalWGANGenerator(
        latent_dim=8,
        condition_dim=5,
        output_length=129,
        hidden_channels=32,
    )
    critic = ConditionalWGANCritic(condition_dim=5, base_channels=8)
    latent = torch.randn(4, 8)
    condition = torch.rand(4, 5)
    generated = generator(latent, condition)
    assert generated.shape == (4, 1, 129)
    score = critic(generated, condition)
    assert score.shape == (4,)
    penalty = gradient_penalty(critic, torch.randn_like(generated), generated, condition)
    assert penalty.ndim == 0
    assert torch.isfinite(penalty)
