from __future__ import annotations

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import apply_overrides, load_yaml
from .data.dataset import AFWindowDataset
from .data.signal_features import (
    CONDITION_NAMES,
    denormalize_conditions,
    extract_window_features,
)
from .losses import (
    LossComputer,
    batch_spectral_moment_loss,
    conditioned_spectral_moment_loss,
)
from .models import ConditionalVAEPINN
from .utils import append_jsonl, choose_device, parameter_count, save_json, seed_everything


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _mean_metrics(records: list[dict[str, float]]) -> dict[str, float]:
    totals: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for key, value in record.items():
            totals[key].append(value)
    return {key: float(sum(values) / len(values)) for key, values in totals.items()}


def _configure_trainable_parameters(
    model: ConditionalVAEPINN,
    train_config: dict[str, Any],
) -> tuple[list[torch.nn.Parameter], list[str], list[str]]:
    """Apply prefix-based freezing before the optimizer is constructed."""
    trainable_prefixes = [
        str(value) for value in train_config.get("trainable_parameter_prefixes", [])
    ]
    frozen_prefixes = [
        str(value) for value in train_config.get("freeze_parameter_prefixes", [])
    ]
    parameter_names = [name for name, _ in model.named_parameters()]

    def matches(name: str, prefix: str) -> bool:
        return name == prefix or name.startswith(prefix + ".")

    for prefix in trainable_prefixes + frozen_prefixes:
        if not any(matches(name, prefix) for name in parameter_names):
            raise ValueError(f"Parameter prefix matched nothing: {prefix}")

    trainable_names: list[str] = []
    frozen_names: list[str] = []
    parameters: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if trainable_prefixes:
            parameter.requires_grad_(
                any(matches(name, prefix) for prefix in trainable_prefixes)
            )
        elif any(matches(name, prefix) for prefix in frozen_prefixes):
            parameter.requires_grad_(False)
        if parameter.requires_grad:
            trainable_names.append(name)
            parameters.append(parameter)
        else:
            frozen_names.append(name)
    if not parameters:
        raise ValueError("Training configuration froze every model parameter")
    return parameters, trainable_names, frozen_names


def _validation_selection_score(
    validation_metrics: dict[str, float],
    loss_config: dict[str, Any],
    train_config: dict[str, Any],
) -> float:
    configured = train_config.get("selection_loss_weights")
    if configured is None:
        configured = {
            "waveform_l1": float(loss_config.get("waveform_l1", 1.0)),
            "mrstft": float(loss_config.get("mrstft", 0.0)),
        }
    score = 0.0
    for name, weight in configured.items():
        if name not in validation_metrics:
            raise KeyError(f"Unknown validation selection metric: {name}")
        score += float(weight) * validation_metrics[name]
    return score


def train_epoch(
    model: ConditionalVAEPINN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    losses: LossComputer,
    device: torch.device,
    epoch: int,
    grad_clip: float,
    scaler: torch.amp.GradScaler,
    amp_enabled: bool,
) -> dict[str, float]:
    model.train()
    records: list[dict[str, float]] = []
    for batch in tqdm(loader, desc=f"train {epoch + 1}", leave=False):
        batch = _move_batch(batch, device)
        batch["time"].requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            output = model(batch["signal"], batch["time"], batch["condition"])
            total, metrics = losses(output, batch, model.generator, epoch, compute_physics=True)
            prior_weight = float(losses.config.get("prior_spectral_moment", 0.0))
            if prior_weight > 0.0:
                prior_output = model.sample(batch["time"], batch["condition"])
                prior_fidelity = batch_spectral_moment_loss(
                    prior_output["ecg"], batch["signal"]
                )
                total = total + prior_weight * prior_fidelity
                metrics["prior_spectral_moment"] = prior_fidelity.detach()
                metrics["total"] = total.detach()
            conditioned_prior_weight = float(
                losses.config.get(
                    "prior_conditioned_spectral_moment", 0.0
                )
            )
            if conditioned_prior_weight > 0.0:
                conditioned_prior_output = model.sample(
                    batch["time"], batch["condition"]
                )
                conditioned_prior_fidelity = conditioned_spectral_moment_loss(
                    conditioned_prior_output["ecg"], batch["signal"]
                )
                total = (
                    total
                    + conditioned_prior_weight * conditioned_prior_fidelity
                )
                metrics["prior_conditioned_spectral_moment"] = (
                    conditioned_prior_fidelity.detach()
                )
                metrics["total"] = total.detach()
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            grad_clip,
        )
        scaler.step(optimizer)
        scaler.update()
        records.append({key: float(value.cpu()) for key, value in metrics.items()})
    return _mean_metrics(records)


@torch.no_grad()
def validate_epoch(
    model: ConditionalVAEPINN,
    loader: DataLoader,
    losses: LossComputer,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    model.eval()
    records: list[dict[str, float]] = []
    for batch in loader:
        batch = _move_batch(batch, device)
        output = model(batch["signal"], batch["time"], batch["condition"], deterministic=True)
        _, metrics = losses(output, batch, model.generator, epoch, compute_physics=False)
        records.append({key: float(value.cpu()) for key, value in metrics.items()})
    return _mean_metrics(records)


@torch.no_grad()
def validate_prior_fidelity(
    model: ConditionalVAEPINN,
    loader: DataLoader,
    device: torch.device,
    maximum: int,
    seed: int,
) -> float:
    """Evaluate deterministic prior samples against validation ECG statistics."""
    model.eval()
    real_batches: list[torch.Tensor] = []
    generated_batches: list[torch.Tensor] = []
    remaining = max(1, int(maximum))
    random = torch.Generator(device=device).manual_seed(int(seed))
    for batch in loader:
        if remaining <= 0:
            break
        batch = _move_batch(batch, device)
        size = min(int(batch["signal"].shape[0]), remaining)
        condition = batch["condition"][:size]
        time = batch["time"][:size]
        z_morph = torch.randn(
            size,
            model.z_morph,
            generator=random,
            device=device,
        )
        z_rhythm = torch.randn(
            size,
            model.z_rhythm,
            generator=random,
            device=device,
        )
        generated = model.sample(time, condition, z_morph, z_rhythm)["ecg"]
        real_batches.append(batch["signal"][:size].float().cpu())
        generated_batches.append(generated.float().cpu())
        remaining -= size
    real = torch.cat(real_batches, dim=0)
    generated = torch.cat(generated_batches, dim=0)
    return float(batch_spectral_moment_loss(generated, real))


def _safe_pearson(target: np.ndarray, measured: np.ndarray) -> float:
    if target.size < 2 or np.std(target) <= 1e-8 or np.std(measured) <= 1e-8:
        return 0.0
    return float(np.corrcoef(target, measured)[0, 1])


@torch.no_grad()
def validate_condition_preserving_prior(
    model: ConditionalVAEPINN,
    loader: DataLoader,
    device: torch.device,
    maximum: int,
    seed: int,
    condition_ranges: dict[str, Any],
    sample_rate_hz: float,
    amplitude_scale_mv: float,
    condition_scales: dict[str, Any],
) -> dict[str, float]:
    """Validate prior fidelity and conditions from the final rendered ECG.

    The same independent signal-feature extractor used by the paper evaluation
    measures HR, RR-CV, and dominant f-wave frequency.  These non-differentiable
    metrics are used only for checkpoint selection, not backpropagation.
    """
    model.eval()
    real_batches: list[torch.Tensor] = []
    generated_batches: list[torch.Tensor] = []
    condition_batches: list[torch.Tensor] = []
    remaining = max(1, int(maximum))
    random = torch.Generator(device=device).manual_seed(int(seed))
    for batch in loader:
        if remaining <= 0:
            break
        batch = _move_batch(batch, device)
        size = min(int(batch["signal"].shape[0]), remaining)
        condition = batch["condition"][:size]
        time = batch["time"][:size]
        z_morph = torch.randn(
            size, model.z_morph, generator=random, device=device
        )
        z_rhythm = torch.randn(
            size, model.z_rhythm, generator=random, device=device
        )
        generated = model.sample(
            time, condition, z_morph, z_rhythm
        )["ecg"]
        real_batches.append(batch["signal"][:size].float().cpu())
        generated_batches.append(generated.float().cpu())
        condition_batches.append(condition.float().cpu())
        remaining -= size

    real = torch.cat(real_batches, dim=0)
    generated = torch.cat(generated_batches, dim=0)
    normalized_conditions = torch.cat(condition_batches, dim=0).numpy()
    physical_conditions = denormalize_conditions(
        normalized_conditions, condition_ranges
    )
    measured_rows: list[list[float]] = []
    valid_rr = 0
    for waveform in generated.squeeze(1).numpy():
        features, _ = extract_window_features(
            waveform * float(amplitude_scale_mv), float(sample_rate_hz)
        )
        measured_rows.append(
            [features.mean_hr, features.rr_cv, features.fwave_hz]
        )
        valid_rr += int(features.num_r_peaks >= 2)
    measured = np.asarray(measured_rows, dtype=np.float64)
    condition_indices = {
        name: index for index, name in enumerate(CONDITION_NAMES)
    }
    names = ("mean_hr", "rr_cv", "fwave_hz")
    metrics: dict[str, float] = {
        "prior_conditioned_spectral_moment": float(
            conditioned_spectral_moment_loss(generated, real)
        ),
        "condition_valid_rr_fraction": float(valid_rr / len(measured)),
    }
    normalized_errors = []
    metric_names = {
        "mean_hr": "condition_hr_mae_bpm",
        "rr_cv": "condition_rr_cv_mae",
        "fwave_hz": "condition_fwave_mae_hz",
    }
    correlation_names = {
        "mean_hr": "condition_hr_pearson",
        "rr_cv": "condition_rr_cv_pearson",
        "fwave_hz": "condition_fwave_pearson",
    }
    for measured_index, name in enumerate(names):
        target = physical_conditions[:, condition_indices[name]].astype(
            np.float64
        )
        actual = measured[:, measured_index]
        mae = float(np.mean(np.abs(target - actual)))
        metrics[metric_names[name]] = mae
        metrics[correlation_names[name]] = _safe_pearson(target, actual)
        scale = max(float(condition_scales[name]), 1e-8)
        normalized_errors.append(mae / scale)
    metrics["condition_consistency"] = float(np.mean(normalized_errors))
    return metrics


def _save_checkpoint(
    path: Path,
    model: ConditionalVAEPINN,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    epoch: int,
    best_validation: float,
    best_waveform: float,
    epochs_without_improvement: int,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "epoch": epoch,
            "best_validation": best_validation,
            "best_waveform": best_waveform,
            "epochs_without_improvement": epochs_without_improvement,
            "scheduler": scheduler.state_dict(),
        },
        path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train conditional CVAE-PINN for AF generation")
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Load matching model weights only and start a new experiment",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.resume and args.init_from:
        raise ValueError("Use either --resume or --init-from, not both")
    config = apply_overrides(load_yaml(args.config), args.overrides)
    seed_everything(int(config["seed"]))
    device = choose_device(args.device)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(args.config).resolve(), output_dir / "source_config.yaml")
    with (output_dir / "effective_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    train_data = AFWindowDataset(config["data"]["root"], "train")
    validation_data = AFWindowDataset(config["data"]["root"], "val")
    train_config = config["train"]
    loader_options = {
        "batch_size": int(train_config["batch_size"]),
        "num_workers": int(train_config.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_data, shuffle=True, drop_last=True, **loader_options)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)

    model = ConditionalVAEPINN(
        config["model"], condition_ranges=config["data"].get("condition_ranges")
    ).to(device)
    if args.init_from:
        source_checkpoint = torch.load(args.init_from, map_location=device, weights_only=False)
        source_state = source_checkpoint["model"]
        target_state = model.state_dict()
        compatible = {
            key: value
            for key, value in source_state.items()
            if key in target_state and target_state[key].shape == value.shape
        }
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        skipped = sorted(set(source_state) - set(compatible))
        print(
            f"initialized {len(compatible)}/{len(target_state)} tensors from {args.init_from}; "
            f"new={len(missing)} skipped={len(skipped)} unexpected={len(unexpected)}"
        )
    trainable_parameters, trainable_names, frozen_names = (
        _configure_trainable_parameters(model, train_config)
    )
    loss_computer = LossComputer(config["loss"]).to(device)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config.get("weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(train_config.get("scheduler_factor", 0.5)),
        patience=int(train_config.get("scheduler_patience", 5)),
        min_lr=float(train_config.get("minimum_learning_rate", 1e-6)),
    )
    amp_enabled = bool(train_config.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    start_epoch, best_validation = 0, float("inf")
    best_waveform = float("inf")
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_validation = float(checkpoint.get("best_validation", best_validation))
        best_waveform = float(checkpoint.get("best_waveform", best_waveform))
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", epochs_without_improvement)
        )
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    print(
        f"device={device} parameters={parameter_count(model):,} "
        f"trainable_parameters={trainable_count:,} "
        f"train={len(train_data)} val={len(validation_data)}"
    )
    if frozen_names:
        print(
            f"parameter freezing active: trainable_tensors={len(trainable_names)} "
            f"frozen_tensors={len(frozen_names)}"
        )
        print("trainable tensor prefixes: " + ", ".join(trainable_names))
    csv_path = output_dir / "metrics.csv"
    last_completed_epoch = start_epoch
    stopped_early = False
    for epoch in range(start_epoch, int(train_config["epochs"])):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            loss_computer,
            device,
            epoch,
            float(train_config.get("grad_clip", 5.0)),
            scaler,
            amp_enabled,
        )
        validation_metrics = validate_epoch(
            model, validation_loader, loss_computer, device, epoch
        )
        prior_validation_samples = int(
            train_config.get("prior_validation_samples", 0)
        )
        if prior_validation_samples > 0:
            validation_metrics["prior_spectral_moment"] = validate_prior_fidelity(
                model,
                validation_loader,
                device,
                prior_validation_samples,
                int(config["seed"])
                + int(train_config.get("prior_validation_seed_offset", 90_000)),
            )
        condition_validation_samples = int(
            train_config.get("condition_validation_samples", 0)
        )
        if condition_validation_samples > 0:
            validation_metrics.update(
                validate_condition_preserving_prior(
                    model,
                    validation_loader,
                    device,
                    condition_validation_samples,
                    int(config["seed"])
                    + int(
                        train_config.get(
                            "condition_validation_seed_offset", 120_000
                        )
                    ),
                    config["data"]["condition_ranges"],
                    float(config["data"]["target_fs"]),
                    float(config["data"]["amplitude_scale_mv"]),
                    dict(
                        train_config.get(
                            "condition_validation_scales",
                            {
                                "mean_hr": 2.0,
                                "rr_cv": 0.03,
                                "fwave_hz": 0.02,
                            },
                        )
                    ),
                )
            )
        validation_score = _validation_selection_score(
            validation_metrics,
            config["loss"],
            train_config,
        )
        scheduler.step(validation_score)
        record = {
            "epoch": epoch + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation_selection_score": validation_score,
            **{f"train/{key}": value for key, value in train_metrics.items()},
            **{f"val/{key}": value for key, value in validation_metrics.items()},
        }
        append_jsonl(output_dir / "metrics.jsonl", record)
        new_file = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if new_file:
                writer.writeheader()
            writer.writerow(record)

        waveform_improved = validation_score < best_waveform
        if waveform_improved:
            best_waveform = validation_score
        selection_start = int(train_config.get("selection_start_epoch", 1))
        eligible = (epoch + 1) >= selection_start
        improved = eligible and validation_score < best_validation
        if improved:
            best_validation = validation_score
            epochs_without_improvement = 0
        elif eligible:
            epochs_without_improvement += 1
        _save_checkpoint(
            output_dir / "latest.pt",
            model,
            optimizer,
            config,
            epoch,
            best_validation,
            best_waveform,
            epochs_without_improvement,
            scheduler,
        )
        if waveform_improved:
            _save_checkpoint(
                output_dir / "best_waveform.pt",
                model,
                optimizer,
                config,
                epoch,
                best_validation,
                best_waveform,
                epochs_without_improvement,
                scheduler,
            )
        if improved:
            _save_checkpoint(
                output_dir / "best.pt",
                model,
                optimizer,
                config,
                epoch,
                best_validation,
                best_waveform,
                epochs_without_improvement,
                scheduler,
            )
        if (epoch + 1) % int(train_config.get("save_every", 10)) == 0:
            _save_checkpoint(
                output_dir / f"epoch_{epoch + 1:04d}.pt",
                model,
                optimizer,
                config,
                epoch,
                best_validation,
                best_waveform,
                epochs_without_improvement,
                scheduler,
            )
        peak_memory = (
            f" peak_vram={torch.cuda.max_memory_allocated(device) / 1024**3:.2f}GiB"
            if device.type == "cuda"
            else ""
        )
        morphology_metrics = ""
        if any(
            float(config["loss"].get(name, 0.0)) > 0.0
            for name in (
                "qrs_prominence",
                "extreme_amplitude",
                "ventricular_fwave_ratio",
            )
        ):
            morphology_metrics = (
                f" val_qrs={validation_metrics['qrs_prominence']:.4f} "
                f"val_extreme={validation_metrics['extreme_amplitude']:.4f} "
                f"val_vf={validation_metrics['diagnostic/ventricular_fwave_ratio']:.2f}"
            )
        prior_metrics = ""
        if "prior_spectral_moment" in validation_metrics:
            prior_metrics = (
                " val_prior="
                f"{validation_metrics['prior_spectral_moment']:.4f}"
            )
        elif "prior_conditioned_spectral_moment" in validation_metrics:
            prior_metrics = (
                " val_prior_cond="
                f"{validation_metrics['prior_conditioned_spectral_moment']:.4f}"
            )
        condition_metrics = ""
        if "condition_consistency" in validation_metrics:
            condition_metrics = (
                f" val_cond={validation_metrics['condition_consistency']:.3f}"
                f" val_hr={validation_metrics['condition_hr_mae_bpm']:.2f}"
                f" val_rrcv={validation_metrics['condition_rr_cv_mae']:.4f}"
                f" val_ff={validation_metrics['condition_fwave_mae_hz']:.3f}"
            )
        print(
            f"epoch={epoch + 1:03d} train={train_metrics['total']:.4f} "
            f"val_l1={validation_metrics['waveform_l1']:.4f} "
            f"val_stft={validation_metrics['mrstft']:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
            f"{morphology_metrics}{prior_metrics}{condition_metrics}{peak_memory}"
        )
        last_completed_epoch = epoch + 1
        patience = int(train_config.get("early_stopping_patience", 0))
        if eligible and patience > 0 and epochs_without_improvement >= patience:
            print(
                f"early stopping at epoch {epoch + 1}: no eligible validation improvement "
                f"for {epochs_without_improvement} epochs"
            )
            stopped_early = True
            break
    save_json(
        output_dir / "training_complete.json",
        {
            "completed": True,
            "final_epoch": last_completed_epoch,
            "target_epochs": int(train_config["epochs"]),
            "stopped_early": stopped_early,
            "best_validation": best_validation,
            "best_waveform": best_waveform,
        },
    )


if __name__ == "__main__":
    main()
