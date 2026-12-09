from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# This project is normally run over SSH on a headless Linux server.  Force a
# file-only backend so saving previews never triggers X11/Xmanager.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data.dataset import make_time_grid
from .data.signal_features import CONDITION_NAMES, denormalize_conditions, normalize_conditions
from .models import ConditionalVAEPINN
from .utils import choose_device, seed_everything


def _conditions_from_csv(path: Path, ranges: dict) -> np.ndarray:
    frame = pd.read_csv(path)
    missing = [name for name in CONDITION_NAMES if name not in frame]
    if missing:
        raise ValueError(f"Condition CSV is missing columns: {missing}")
    return normalize_conditions(frame[list(CONDITION_NAMES)].to_numpy(np.float32), ranges)


def _condition_grid(num_samples: int, ranges: dict) -> np.ndarray:
    rows = []
    for heart_rate in (60.0, 90.0, 120.0):
        for rr_cv in (0.10, 0.25, 0.40):
            for fwave_hz in (4.0, 6.0, 8.0):
                rows.append([heart_rate, rr_cv, fwave_hz, 1.0, 0.05])
    values = np.asarray([rows[index % len(rows)] for index in range(num_samples)], dtype=np.float32)
    return normalize_conditions(values, ranges)


def _empirical_conditions(data_root: Path, num_samples: int, seed: int) -> np.ndarray:
    available = np.load(data_root / "train" / "conditions.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(available), size=num_samples)
    return np.asarray(available[indices], dtype=np.float32)


def _apply_global_lead_polarity(
    output: dict[str, torch.Tensor],
    z_morph: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Apply one orientation sign to the ECG and every additive component.

    Lead orientation is a recording convention rather than ventricular
    physiology.  A global transform preserves the exact component sum and does
    not alter RR, phase, beat masks or any amplitude magnitude.
    """

    if mode == "fixed_positive":
        polarity = torch.ones(
            z_morph.shape[0], 1, 1, device=z_morph.device, dtype=z_morph.dtype
        )
    elif mode == "symmetric_latent":
        polarity = torch.where(
            z_morph[:, :1] >= 0.0,
            torch.ones_like(z_morph[:, :1]),
            -torch.ones_like(z_morph[:, :1]),
        ).unsqueeze(-1)
    else:
        raise ValueError(
            "generation.global_lead_polarity must be 'fixed_positive' or "
            "'symmetric_latent'"
        )
    for key in (
        "ecg",
        "ventricular",
        "fwave",
        "baseline",
        "noise",
        "structured_ecg",
        "neural_residual",
    ):
        # ``structured_ecg`` and ``neural_residual`` were introduced by the
        # optional V5.5 refiner.  Older checkpoints and lightweight unit-test
        # fixtures legitimately omit them, so preserve backward compatibility.
        if key in output:
            output[key] = output[key] * polarity
    output["ventricular_polarity"] = (
        output["ventricular_polarity"] * polarity
    )
    return polarity


def generate(checkpoint_path: Path, output_path: Path, args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    seed = int(args.seed if args.seed is not None else config["seed"])
    seed_everything(seed)
    ranges = config["data"]["condition_ranges"]
    number = int(args.num_samples or config.get("generation", {}).get("num_samples", 256))
    if args.conditions:
        conditions = _conditions_from_csv(args.conditions, ranges)
        number = len(conditions)
    elif args.grid:
        conditions = _condition_grid(number, ranges)
    else:
        conditions = _empirical_conditions(Path(config["data"]["root"]), number, seed)

    model = ConditionalVAEPINN(config["model"], condition_ranges=ranges).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    fs = float(config["data"]["target_fs"])
    length = int(round(fs * float(config["data"]["duration_seconds"])))
    batch_size = int(args.batch_size or config.get("generation", {}).get("batch_size", 32))
    lead_polarity_mode = str(
        config.get("generation", {}).get(
            "global_lead_polarity", "fixed_positive"
        )
    )
    generated: dict[str, list[np.ndarray]] = {
        "signals": [], "ventricular": [], "fwaves": [], "baseline": [], "noise": [],
        "structured_ecg": [], "neural_residual": [], "refiner_gate": [],
        "instantaneous_frequency": [], "beat_rr": [], "beat_mask": [],
        "beat_start_delay": [], "ventricular_gain": [],
        "ventricular_polarity": [],
        "hard_qrs_gain": [], "target_qrs_prominence_mv": [],
        "global_lead_polarity": [],
    }
    z_morph_all, z_rhythm_all = [], []
    rng = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for start in range(0, number, batch_size):
            stop = min(number, start + batch_size)
            condition = torch.from_numpy(conditions[start:stop]).to(device)
            time = make_time_grid(length, fs, stop - start).to(device)
            z_morph = torch.randn(stop - start, model.z_morph, generator=rng, device=device)
            z_rhythm = torch.randn(stop - start, model.z_rhythm, generator=rng, device=device)
            output = model.sample(time, condition, z_morph, z_rhythm)
            global_polarity = _apply_global_lead_polarity(
                output, z_morph, lead_polarity_mode
            )
            generated["signals"].append(output["ecg"].squeeze(1).cpu().numpy())
            generated["ventricular"].append(output["ventricular"].squeeze(1).cpu().numpy())
            generated["fwaves"].append(output["fwave"].squeeze(1).cpu().numpy())
            generated["baseline"].append(output["baseline"].squeeze(1).cpu().numpy())
            generated["noise"].append(output["noise"].squeeze(1).cpu().numpy())
            generated["structured_ecg"].append(
                output["structured_ecg"].squeeze(1).cpu().numpy()
            )
            generated["neural_residual"].append(
                output["neural_residual"].squeeze(1).cpu().numpy()
            )
            generated["refiner_gate"].append(
                output["refiner_gate"].squeeze(1).cpu().numpy()
            )
            generated["instantaneous_frequency"].append(
                output["instantaneous_frequency"].squeeze(-1).cpu().numpy()
            )
            generated["beat_rr"].append(output["beat_rr"].cpu().numpy())
            generated["beat_mask"].append(output["beat_mask"].cpu().numpy())
            generated["beat_start_delay"].append(
                output["beat_start_delay"].cpu().numpy()
            )
            generated["ventricular_gain"].append(
                output["ventricular_gain"].squeeze(-1).cpu().numpy()
            )
            generated["ventricular_polarity"].append(
                output["ventricular_polarity"].squeeze(-1).cpu().numpy()
            )
            generated["hard_qrs_gain"].append(
                output["hard_qrs_gain"].squeeze(-1).cpu().numpy()
            )
            generated["target_qrs_prominence_mv"].append(
                output["target_qrs_prominence_mv"].cpu().numpy()
            )
            generated["global_lead_polarity"].append(
                global_polarity.squeeze(-1).cpu().numpy()
            )
            z_morph_all.append(z_morph.cpu().numpy())
            z_rhythm_all.append(z_rhythm.cpu().numpy())

    payload = {key: np.concatenate(value, axis=0) for key, value in generated.items()}
    payload.update(
        {
            "conditions": conditions,
            "conditions_physical": denormalize_conditions(conditions, ranges),
            "condition_names": np.asarray(CONDITION_NAMES),
            "z_morph": np.concatenate(z_morph_all),
            "z_rhythm": np.concatenate(z_rhythm_all),
            "fs": np.asarray(fs),
            "amplitude_scale_mv": np.asarray(config["data"]["amplitude_scale_mv"]),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)

    preview = output_path.with_suffix(".png")
    time_axis = np.arange(length) / fs
    fig, axes = plt.subplots(min(4, number), 1, figsize=(12, 7), sharex=True)
    axes = np.atleast_1d(axes)
    for index, axis in enumerate(axes):
        axis.plot(time_axis, payload["signals"][index], linewidth=0.8)
        values = payload["conditions_physical"][index]
        axis.set_title(f"HR={values[0]:.0f}, RR-CV={values[1]:.2f}, f={values[2]:.1f} Hz")
        axis.set_ylabel("scaled")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(preview, dpi=160)
    plt.close(fig)
    print(f"saved {number} samples to {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample AF ECG without providing a target ECG")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--conditions", type=Path, default=None, help="CSV in physical units")
    parser.add_argument("--grid", action="store_true", help="Use a controllability grid")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate(args.checkpoint.resolve(), args.output.resolve(), args)


if __name__ == "__main__":
    main()
