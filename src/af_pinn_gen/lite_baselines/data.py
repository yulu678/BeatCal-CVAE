from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CONDITION_NAMES = ["mean_hr", "rr_cv", "fwave_hz", "amplitude_mv", "noise_mv"]


def metadata(root: Path, settings: dict) -> dict:
    path = root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Restore the original processed training data first.")
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if float(manifest.get("target_fs", 0)) != settings["sampling_rate"]:
        raise ValueError(f"Expected {settings['sampling_rate']} Hz in {path}")
    scale = manifest.get("amplitude_scale_mv")
    if scale is None or float(scale) != settings["amplitude_scale_mv"]:
        raise ValueError(f"{path} must declare amplitude_scale_mv={settings['amplitude_scale_mv']}")
    return {"fs": settings["sampling_rate"], "amplitude_scale_mv": float(scale),
            "manifest_sha256": hashlib.sha256(raw).hexdigest()}


class Windows(Dataset):
    def __init__(self, root: Path, split: str, settings: dict, conditional: bool):
        self.meta = metadata(root, settings)
        path = root / split / "signals.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Do not substitute the external AFDB test signals.")
        self.signals = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.signals.ndim != 2 or self.signals.shape[1] != settings["length"] or not len(self.signals):
            raise ValueError(f"Expected nonempty [N,{settings['length']}] at {path}, got {self.signals.shape}")
        self.conditions = None
        if conditional:
            self.conditions = normalized_conditions(root / split / "conditions.npy")
            if len(self.conditions) != len(self.signals):
                raise ValueError("Signal and condition row counts differ")

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, index):
        value = np.array(self.signals[index], dtype=np.float32, copy=True)
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite input signal at row {index}")
        condition = (np.array(self.conditions[index], dtype=np.float32, copy=True)
                     if self.conditions is not None else np.zeros(5, dtype=np.float32))
        return torch.from_numpy(value)[None], torch.from_numpy(condition)


def normalized_conditions(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing normalized five-column conditions: {path}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.ndim != 2 or values.shape[1] != 5 or not len(values):
        raise ValueError(f"Expected nonempty normalized [N,5] at {path}, got {values.shape}")
    if not np.isfinite(values).all() or np.min(values) < -1e-6 or np.max(values) > 1 + 1e-6:
        raise ValueError(f"Conditions in {path} must be finite and normalized to [0,1]")
    return values


def sample_conditions(root: Path, split: str, number: int, seed: int,
                      settings: dict, replace: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    available = normalized_conditions(root / split / "conditions.npy")
    if not replace and number > len(available):
        raise ValueError(f"Requested {number} distinct conditions, only {len(available)} available")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(available), number, replace=replace)
    normalized = np.array(available[indices], dtype=np.float32, copy=True)
    bounds = np.asarray(settings["condition_ranges"], dtype=np.float32)
    physical = bounds[:, 0] + normalized * (bounds[:, 1] - bounds[:, 0])
    return normalized, physical, indices


def check_record_overlap(root: Path) -> None:
    paths = [root / split / "meta.jsonl" for split in ("train", "val")]
    if all(path.exists() for path in paths):
        groups = []
        for path in paths:
            with path.open(encoding="utf-8-sig") as handle:
                groups.append({str(json.loads(line)["record"]) for line in handle if line.strip()})
        overlap = groups[0] & groups[1]
        if overlap:
            raise ValueError(f"Record leakage between train/val: {sorted(overlap)[:10]}")
