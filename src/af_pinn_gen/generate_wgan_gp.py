from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .baselines import ConditionalWGANGenerator
from .data.signal_features import CONDITION_NAMES, denormalize_conditions, normalize_conditions
from .utils import choose_device, seed_everything


def _conditions_from_csv(path: Path, ranges: dict) -> np.ndarray:
    frame = pd.read_csv(path)
    missing = [name for name in CONDITION_NAMES if name not in frame]
    if missing:
        raise ValueError(f"Condition CSV is missing columns: {missing}")
    physical = frame[list(CONDITION_NAMES)].to_numpy(np.float32)
    return normalize_conditions(physical, ranges)


def _empirical_conditions(root: Path, number: int, seed: int) -> np.ndarray:
    values = np.load(root / "train" / "conditions.npy", mmap_mode="r")
    random = np.random.default_rng(seed)
    indices = random.integers(0, len(values), size=number)
    return np.asarray(values[indices], dtype=np.float32)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate ECG with the conditional WGAN-GP baseline")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--conditions", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    seed_everything(args.seed)
    ranges = config["data"]["condition_ranges"]
    if args.conditions is not None:
        conditions = _conditions_from_csv(args.conditions, ranges)
    else:
        conditions = _empirical_conditions(
            Path(config["data"]["root"]), args.num_samples, args.seed
        )
    number = len(conditions)
    fs = float(config["data"]["target_fs"])
    length = int(round(fs * float(config["data"]["duration_seconds"])))
    model_config = config["model"]
    generator = ConditionalWGANGenerator(
        latent_dim=int(model_config["latent_dim"]),
        condition_dim=int(model_config.get("condition_dim", 5)),
        output_length=length,
        hidden_channels=int(model_config.get("generator_channels", 256)),
    ).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    random = torch.Generator(device=device).manual_seed(args.seed)
    signals = []
    latent_values = []
    with torch.no_grad():
        for start in range(0, number, args.batch_size):
            stop = min(number, start + args.batch_size)
            condition = torch.from_numpy(conditions[start:stop]).to(device)
            latent = torch.randn(
                stop - start,
                generator.latent_dim,
                generator=random,
                device=device,
            )
            signals.append(generator(latent, condition).squeeze(1).cpu().numpy())
            latent_values.append(latent.cpu().numpy())
    payload = {
        "signals": np.concatenate(signals, axis=0).astype(np.float32),
        "conditions": conditions,
        "conditions_physical": denormalize_conditions(conditions, ranges),
        "condition_names": np.asarray(CONDITION_NAMES),
        "latent": np.concatenate(latent_values, axis=0),
        "fs": np.asarray(fs),
        "amplitude_scale_mv": np.asarray(config["data"]["amplitude_scale_mv"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)

    time = np.arange(length) / fs
    figure, axes = plt.subplots(min(4, number), 1, figsize=(12, 7), sharex=True)
    axes = np.atleast_1d(axes)
    for index, axis in enumerate(axes):
        axis.plot(time, payload["signals"][index], linewidth=0.8)
        values = payload["conditions_physical"][index]
        axis.set_title(
            f"HR={values[0]:.0f}, RR-CV={values[1]:.2f}, f={values[2]:.1f} Hz"
        )
        axis.set_ylabel("scaled")
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout()
    figure.savefig(args.output.with_suffix(".png"), dpi=160)
    plt.close(figure)
    print(f"saved {number} WGAN-GP samples to {args.output.resolve()}")


if __name__ == "__main__":
    main()
