from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from af_pinn_gen.config import PROJECT_ROOT


class ExternalSignalDataset(Dataset):
    """Read the exact normalized windows used by the CVAE-PINN experiments."""

    def __init__(self, root: str | Path, split: str, expected_length: int | None = None):
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.signals = np.load(self.root / split / "signals.npy", mmap_mode="r")
        if self.signals.ndim != 2:
            raise ValueError(f"Expected [windows, samples], got {self.signals.shape}")
        if expected_length is not None and self.signals.shape[1] != expected_length:
            raise ValueError(
                f"Expected {expected_length} samples, got {self.signals.shape[1]}"
            )

    def __len__(self) -> int:
        return int(len(self.signals))

    def __getitem__(self, index: int) -> torch.Tensor:
        signal = np.array(self.signals[index], dtype=np.float32, copy=True)
        return torch.from_numpy(signal).unsqueeze(0)


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_dataset_metadata(root: str | Path) -> dict[str, float]:
    root = Path(root).expanduser().resolve()
    with (root / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    return {
        "fs": float(manifest["target_fs"]),
        "amplitude_scale_mv": float(manifest.get("amplitude_scale_mv", 5.0)),
    }


def import_official_module(repo: str | Path, source_subdir: str, module: str) -> Any:
    repo_path = project_path(repo)
    source = repo_path / source_subdir if source_subdir else repo_path
    if not source.exists():
        raise FileNotFoundError(
            f"Official repository source is missing: {source}. "
            "Run scripts/setup_external_baselines.sh first."
        )
    source_text = str(source)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    return importlib.import_module(module)


def official_revision(repo: str | Path) -> str:
    repo_path = project_path(repo)
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_unconditional_archive(
    output: str | Path,
    signals: np.ndarray,
    fs: float,
    amplitude_scale_mv: float,
    model_name: str,
    official_repo: str,
    revision: str,
    seed: int,
) -> None:
    signals = np.asarray(signals, dtype=np.float32)
    if signals.ndim == 3 and signals.shape[1] == 1:
        signals = signals[:, 0]
    if signals.ndim != 2 or not np.isfinite(signals).all():
        raise ValueError(f"Invalid generated signal array: {signals.shape}")
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        signals=signals,
        fs=np.asarray(float(fs)),
        amplitude_scale_mv=np.asarray(float(amplitude_scale_mv)),
        model_name=np.asarray(model_name),
        conditioning=np.asarray("unconditional_af"),
        official_repo=np.asarray(official_repo),
        official_revision=np.asarray(revision),
        seed=np.asarray(int(seed)),
    )


def checkpoint_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    step_name: str,
    step: int,
    revision: str,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        step_name: int(step),
        "official_revision": revision,
    }

