from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data.dataset import make_time_grid
from .losses import beat_dynamic_features
from .models import ConditionalVAEPINN
from .utils import choose_device, seed_everything


def _derivative(field: torch.Tensor, time: torch.Tensor, retain_graph: bool) -> torch.Tensor:
    return torch.autograd.grad(
        field,
        time,
        grad_outputs=torch.ones_like(field),
        create_graph=False,
        retain_graph=retain_graph,
        only_inputs=True,
    )[0]


def evaluate_physics(
    checkpoint_path: Path,
    conditions_path: Path,
    output_path: Path,
    maximum: int,
    batch_size: int,
    seed: int,
    device_name: str | None,
) -> None:
    device = choose_device(device_name)
    seed_everything(seed)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    ranges = config["data"]["condition_ranges"]
    model = ConditionalVAEPINN(config["model"], condition_ranges=ranges).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    all_conditions = np.load(conditions_path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    if len(all_conditions) > maximum:
        indices = rng.choice(len(all_conditions), maximum, replace=False)
    else:
        indices = np.arange(len(all_conditions))
    conditions = np.asarray(all_conditions[indices], dtype=np.float32)
    fs = float(config["data"]["target_fs"])
    length = int(round(fs * float(config["data"]["duration_seconds"])))
    accumulators: dict[str, list[float]] = {
        "phase_mae_hz": [],
        "phase_rmse_hz": [],
        "phase_nonmonotonic_fraction": [],
        "fwave_mae_hz": [],
        "heart_rate_mae_bpm": [],
        "rr_cv_mae": [],
        "fwave_target_mae_hz": [],
        "beat_rmssd_ms": [],
        "beat_pnn50": [],
        "beat_rr_lag1": [],
        "beat_delta_rr_std_ms": [],
    }

    for start in range(0, len(conditions), batch_size):
        stop = min(len(conditions), start + batch_size)
        condition = torch.from_numpy(conditions[start:stop]).to(device)
        time = make_time_grid(length, fs, stop - start).to(device).requires_grad_(True)
        output = model.sample(time, condition)
        if str(config["model"].get("rhythm_mode", "independent")) in {
            "integrated",
            "calibrated_integrated",
        }:
            delta_time = (time[:, 1:] - time[:, :-1]).clamp_min(1e-7)
            phase_rate_hz = (
                output["phase"][:, 1:] - output["phase"][:, :-1]
            ) / (2.0 * math.pi * delta_time)
            target_frequency = 0.5 * (
                output["instantaneous_frequency"][:, 1:]
                + output["instantaneous_frequency"][:, :-1]
            )
            phase_residual = phase_rate_hz - target_frequency
            phase_steps = output["phase"][:, 1:] - output["phase"][:, :-1]
        else:
            phase_rate_hz = _derivative(output["phase"], time, retain_graph=True) / (2.0 * math.pi)
            phase_residual = phase_rate_hz - output["instantaneous_frequency"]
            phase_steps = phase_rate_hz
        accumulators["phase_mae_hz"].extend(
            phase_residual.abs().mean(dim=(1, 2)).detach().cpu().numpy().tolist()
        )
        accumulators["phase_rmse_hz"].extend(
            phase_residual.square().mean(dim=(1, 2)).sqrt().detach().cpu().numpy().tolist()
        )
        accumulators["phase_nonmonotonic_fraction"].extend(
            (phase_steps <= 0).float().mean(dim=(1, 2)).detach().cpu().numpy().tolist()
        )

        if output["fwave_phase"].shape[-1] > 0:
            oscillator_residuals = []
            for oscillator in range(output["fwave_phase"].shape[-1]):
                retain = oscillator < output["fwave_phase"].shape[-1] - 1
                rate = _derivative(
                    output["fwave_phase"][:, :, oscillator : oscillator + 1],
                    time,
                    retain_graph=retain,
                ) / (2.0 * math.pi)
                oscillator_residuals.append(
                    rate - output["fwave_frequency"][:, :, oscillator : oscillator + 1]
                )
            residual = torch.cat(oscillator_residuals, dim=-1)
            accumulators["fwave_mae_hz"].extend(
                residual.abs().mean(dim=(1, 2)).detach().cpu().numpy().tolist()
            )
        else:
            accumulators["fwave_mae_hz"].extend([float("nan")] * (stop - start))

        decoded = model.generator.decode_conditions(condition)
        if output["beat_rr"].shape[1] >= 3:
            weight = output["beat_mask"].to(output["beat_rr"].dtype)
            count = weight.sum(dim=1).clamp_min(1.0)
            mean_rr = (output["beat_rr"] * weight).sum(dim=1) / count
            rr_variance = (
                (output["beat_rr"] - mean_rr.unsqueeze(1)).square() * weight
            ).sum(dim=1) / count
            mean_hr = 60.0 / mean_rr.clamp_min(1e-4)
            rr_cv = torch.sqrt(rr_variance + 1e-8) / mean_rr.clamp_min(1e-4)
        else:
            mean_hr = output["instantaneous_frequency"].mean(dim=1).squeeze(-1) * 60.0
            period = output["instantaneous_frequency"].squeeze(-1).clamp_min(1e-3).reciprocal()
            rr_cv = period.std(dim=1, unbiased=False) / period.mean(dim=1).clamp_min(1e-4)
        accumulators["heart_rate_mae_bpm"].extend(
            (mean_hr - decoded[:, 0]).abs().detach().cpu().numpy().tolist()
        )
        accumulators["rr_cv_mae"].extend(
            (rr_cv - decoded[:, 1]).abs().detach().cpu().numpy().tolist()
        )
        if output["fwave_frequency"].shape[-1] > 0:
            mean_fwave = output["fwave_frequency"].mean(dim=(1, 2))
            accumulators["fwave_target_mae_hz"].extend(
                (mean_fwave - decoded[:, 2]).abs().detach().cpu().numpy().tolist()
            )
        else:
            accumulators["fwave_target_mae_hz"].extend([float("nan")] * (stop - start))

        if output["beat_rr"].shape[1] >= 3:
            dynamic, _ = beat_dynamic_features(output["beat_rr"], output["beat_mask"])
            accumulators["beat_rmssd_ms"].extend(
                dynamic["rmssd_ms"].detach().cpu().numpy().tolist()
            )
            accumulators["beat_pnn50"].extend(
                dynamic["pnn50"].detach().cpu().numpy().tolist()
            )
            accumulators["beat_rr_lag1"].extend(
                dynamic["rr_lag1"].detach().cpu().numpy().tolist()
            )
            accumulators["beat_delta_rr_std_ms"].extend(
                dynamic["delta_rr_std_ms"].detach().cpu().numpy().tolist()
            )
        else:
            for name in (
                "beat_rmssd_ms",
                "beat_pnn50",
                "beat_rr_lag1",
                "beat_delta_rr_std_ms",
            ):
                accumulators[name].extend([float("nan")] * (stop - start))

    report = {"checkpoint": str(checkpoint_path), "num_samples": len(conditions)}
    for name, values in accumulators.items():
        array = np.asarray(values, dtype=float)
        report[name] = {
            "mean": float(np.nanmean(array)) if np.any(np.isfinite(array)) else float("nan"),
            "std": float(np.nanstd(array)) if np.any(np.isfinite(array)) else float("nan"),
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=True)
    print(json.dumps(report, indent=2, allow_nan=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate PINN residuals on held-out conditions")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--conditions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--maximum", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluate_physics(
        args.checkpoint.resolve(),
        args.conditions.resolve(),
        args.output.resolve(),
        args.maximum,
        args.batch_size,
        args.seed,
        args.device,
    )


if __name__ == "__main__":
    main()
