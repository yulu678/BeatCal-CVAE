from __future__ import annotations

import torch
from torch import nn


class ResidualConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 7, stride=stride, padding=3),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv1d(out_channels, out_channels, 5, padding=2),
            nn.GroupNorm(groups, out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Conv1d(in_channels, out_channels, 1, stride=stride)
        )
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.skip(x))


class ECGEncoder(nn.Module):
    def __init__(self, condition_dim: int, z_morph: int, z_rhythm: int, base_channels: int = 32):
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        layers: list[nn.Module] = [nn.Conv1d(1, channels[0], 11, stride=2, padding=5), nn.SiLU()]
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            layers.append(ResidualConv1d(in_channels, out_channels, stride=2))
            layers.append(ResidualConv1d(out_channels, out_channels))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        feature_dim = channels[-1] + condition_dim
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.SiLU(),
            nn.Dropout(0.1),
        )
        self.morph_mu = nn.Linear(256, z_morph)
        self.morph_logvar = nn.Linear(256, z_morph)
        self.rhythm_mu = nn.Linear(256, z_rhythm)
        self.rhythm_logvar = nn.Linear(256, z_rhythm)

    def forward(self, signal: torch.Tensor, condition: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.pool(self.features(signal)).squeeze(-1)
        shared = self.shared(torch.cat([features, condition], dim=-1))
        return {
            "morph_mu": self.morph_mu(shared),
            "morph_logvar": self.morph_logvar(shared).clamp(-12.0, 8.0),
            "rhythm_mu": self.rhythm_mu(shared),
            "rhythm_logvar": self.rhythm_logvar(shared).clamp(-12.0, 8.0),
        }

