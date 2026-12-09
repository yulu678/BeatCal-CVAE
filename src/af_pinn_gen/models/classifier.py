from __future__ import annotations

import torch
from torch import nn


class ClassifierBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 9, stride=stride, padding=4),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv1d(out_channels, out_channels, 5, padding=2),
            nn.GroupNorm(groups, out_channels),
        )
        self.skip = nn.Conv1d(in_channels, out_channels, 1, stride=stride)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.skip(x))


class ECGClassifier(nn.Module):
    def __init__(self, base_channels: int = 32):
        super().__init__()
        channels = [base_channels, 64, 128, 256]
        self.stem = nn.Sequential(
            nn.Conv1d(1, channels[0], 15, stride=2, padding=7),
            nn.GroupNorm(8, channels[0]),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *[
                ClassifierBlock(in_channels, out_channels, stride=2)
                for in_channels, out_channels in zip(channels[:-1], channels[1:])
            ]
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(channels[-1], 2))

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(signal)))

