from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .signal_features import RHYTHM_TARGET_FILENAME, RHYTHM_TARGET_NAMES, RHYTHM_TARGET_NAMES_FILENAME

def make_time_grid(num_samples: int, fs: float, batch_size: int | None = None) -> torch.Tensor:
    time = torch.arange(num_samples, dtype=torch.float32).unsqueeze(-1) / float(fs)
    if batch_size is not None:
        time = time.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    return time


class AFWindowDataset(Dataset):
    """Memory-mapped fixed-length AF windows created by ``afpinn-preprocess``."""

    def __init__(self, root: str | Path, split: str):
        self.root = Path(root)
        self.split = split
        split_dir = self.root / split
        self.signals = np.load(split_dir / "signals.npy", mmap_mode="r")
        self.conditions = np.load(split_dir / "conditions.npy", mmap_mode="r")
        self.fwaves = np.load(split_dir / "fwaves.npy", mmap_mode="r")
        rhythm_targets_path = split_dir / RHYTHM_TARGET_FILENAME
        if not rhythm_targets_path.exists():
            # Legacy files remain usable for runs with dynamic losses disabled.
            # LossComputer explicitly rejects them for dynamic supervision.
            rhythm_targets_path = split_dir / "rhythm_targets.npy"
        self.rhythm_targets = (
            np.load(rhythm_targets_path, mmap_mode="r")
            if rhythm_targets_path.exists()
            else None
        )
        if self.rhythm_targets is not None:
            if self.rhythm_targets.ndim != 2 or len(self.rhythm_targets) != len(self.signals):
                raise ValueError(f"Rhythm targets do not match signal rows: {rhythm_targets_path}")
            if rhythm_targets_path.name == RHYTHM_TARGET_FILENAME:
                names_path = split_dir / RHYTHM_TARGET_NAMES_FILENAME
                if (
                    self.rhythm_targets.shape[1] != len(RHYTHM_TARGET_NAMES)
                    or not names_path.exists()
                    or tuple(np.load(names_path, allow_pickle=False)) != RHYTHM_TARGET_NAMES
                ):
                    raise ValueError(f"Invalid v2 rhythm target schema: {rhythm_targets_path}")
        qrs_targets_path = split_dir / "qrs_morphology_targets.npy"
        self.qrs_morphology_targets = (
            np.load(qrs_targets_path, mmap_mode="r")
            if qrs_targets_path.exists()
            else None
        )
        with (self.root / "manifest.json").open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        self.fs = float(self.manifest["target_fs"])
        self.num_samples = int(self.signals.shape[-1])
        self.time = make_time_grid(self.num_samples, self.fs)

    def __len__(self) -> int:
        return int(self.signals.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # np.array copies read-only mmap slices and avoids PyTorch warnings.
        signal_tensor = torch.from_numpy(np.array(self.signals[index], dtype=np.float32, copy=True))
        fwave_tensor = torch.from_numpy(np.array(self.fwaves[index], dtype=np.float32, copy=True))
        condition_tensor = torch.from_numpy(
            np.array(self.conditions[index], dtype=np.float32, copy=True)
        )
        item = {
            "signal": signal_tensor.unsqueeze(0),
            "fwave": fwave_tensor.unsqueeze(0),
            "condition": condition_tensor,
            "time": self.time.clone(),
        }
        if self.rhythm_targets is not None:
            item["rhythm_target"] = torch.from_numpy(
                np.array(self.rhythm_targets[index], dtype=np.float32, copy=True)
            )
        if self.qrs_morphology_targets is not None:
            item["qrs_morphology_target"] = torch.from_numpy(
                np.array(
                    self.qrs_morphology_targets[index],
                    dtype=np.float32,
                    copy=True,
                )
            )
        return item


class ClassificationWindowDataset(Dataset):
    def __init__(self, root: str | Path, split: str):
        split_dir = Path(root) / split
        self.signals = np.load(split_dir / "signals.npy", mmap_mode="r")
        self.labels = np.load(split_dir / "labels.npy", mmap_mode="r")

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(np.array(self.signals[index], dtype=np.float32, copy=True)).unsqueeze(0)
        y = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return x, y
