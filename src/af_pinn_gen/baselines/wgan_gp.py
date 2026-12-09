from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _UpsampleBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        groups = max(1, min(8, output_channels // 4))
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(input_channels, output_channels, kernel_size=7, padding=3),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class ConditionalWGANGenerator(nn.Module):
    """Compact conditional 1-D WGAN generator used as a matched baseline."""

    def __init__(
        self,
        latent_dim: int = 64,
        condition_dim: int = 5,
        output_length: int = 2500,
        hidden_channels: int = 256,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.condition_dim = int(condition_dim)
        self.output_length = int(output_length)
        self.hidden_channels = int(hidden_channels)
        self.base_length = int(math.ceil(self.output_length / 16))
        self.condition_encoder = nn.Sequential(
            nn.Linear(self.condition_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )
        self.project = nn.Linear(
            self.latent_dim + 32,
            self.hidden_channels * self.base_length,
        )
        self.network = nn.Sequential(
            _UpsampleBlock(self.hidden_channels, 128),
            _UpsampleBlock(128, 64),
            _UpsampleBlock(64, 32),
            _UpsampleBlock(32, 16),
            nn.Conv1d(16, 1, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(self, latent: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        encoded = self.condition_encoder(condition)
        hidden = self.project(torch.cat([latent, encoded], dim=1))
        hidden = hidden.view(
            latent.shape[0], self.hidden_channels, self.base_length
        )
        signal = self.network(hidden)
        return signal[..., : self.output_length]


class ConditionalWGANCritic(nn.Module):
    """Conditional critic without batch normalization, suitable for WGAN-GP."""

    def __init__(self, condition_dim: int = 5, base_channels: int = 32) -> None:
        super().__init__()
        self.condition_dim = int(condition_dim)
        channels = int(base_channels)
        self.network = nn.Sequential(
            nn.Conv1d(1 + self.condition_dim, channels, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels, channels * 2, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels * 2, channels * 4, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels * 4, channels * 8, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.output = nn.Linear(channels * 8, 1)

    def forward(self, signal: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        condition_map = condition.unsqueeze(-1).expand(-1, -1, signal.shape[-1])
        hidden = self.network(torch.cat([signal, condition_map], dim=1)).squeeze(-1)
        return self.output(hidden).squeeze(1)


def gradient_penalty(
    critic: ConditionalWGANCritic,
    real: torch.Tensor,
    generated: torch.Tensor,
    condition: torch.Tensor,
) -> torch.Tensor:
    alpha = torch.rand(real.shape[0], 1, 1, device=real.device, dtype=real.dtype)
    interpolated = alpha * real + (1.0 - alpha) * generated
    interpolated.requires_grad_(True)
    scores = critic(interpolated, condition)
    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.flatten(1)
    return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()


@torch.no_grad()
def validation_spectral_score(real: torch.Tensor, generated: torch.Tensor) -> float:
    """Low-cost validation-only model-selection score without test-set leakage."""
    real_spectrum = torch.log1p(torch.abs(torch.fft.rfft(real, dim=-1))).mean(dim=0)
    fake_spectrum = torch.log1p(torch.abs(torch.fft.rfft(generated, dim=-1))).mean(dim=0)
    spectral = F.l1_loss(fake_spectrum, real_spectrum)
    moment = torch.abs(generated.mean() - real.mean()) + torch.abs(
        generated.std() - real.std()
    )
    return float((spectral + moment).cpu())
