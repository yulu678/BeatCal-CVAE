from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from af_pinn_gen.config import apply_overrides, load_yaml
from af_pinn_gen.utils import choose_device, seed_everything

from .common import (
    ExternalSignalDataset,
    import_official_module,
    load_dataset_metadata,
    official_revision,
    project_path,
    save_unconditional_archive,
)


OFFICIAL_REPO_URL = "https://github.com/AI4HealthUOL/SSSD-ECG"


def _official_components(config: dict[str, Any]) -> tuple[Any, Any]:
    root = "src/sssd"
    model_module = import_official_module(
        config["external_repo"], root, "models.SSSD_ECG"
    )
    util_module = import_official_module(config["external_repo"], root, "utils.util")
    return model_module.SSSD_ECG, util_module


def _require_cuda(device: torch.device) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "The official SSSD-ECG implementation uses CUDA-bound S4/diffusion "
            "utilities. Run this baseline on the CUDA server."
        )
    torch.cuda.set_device(device.index or 0)


def _diffusion_hyperparams(util: Any, config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    hyperparams = util.calc_diffusion_hyperparams(**config["diffusion"])
    for key, value in hyperparams.items():
        if key != "T":
            hyperparams[key] = value.to(device)
    return hyperparams


def build_model(config: dict[str, Any], device: torch.device) -> tuple[nn.Module, Any, dict[str, Any]]:
    _require_cuda(device)
    model_class, util = _official_components(config)
    model_config = dict(config["model"])
    if int(model_config["in_channels"]) != 1 or int(model_config["out_channels"]) != 1:
        raise ValueError("This paper protocol requires one input and output ECG channel")
    if int(model_config.get("label_embed_classes", 0)) != 0:
        raise ValueError(
            "AF-only SSSD-ECG must remain unconditional; continuous CVAE-PINN "
            "conditions are not disease labels"
        )
    model = model_class(**model_config).to(device)
    diffusion = _diffusion_hyperparams(util, config, device)
    return model, util, diffusion


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    iteration: int,
    revision: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "iteration": int(iteration),
            "official_repo": OFFICIAL_REPO_URL,
            "official_revision": revision,
        },
        path,
    )


def train(config: dict[str, Any], device_name: str | None = None) -> None:
    seed = int(config["seed"])
    seed_everything(seed)
    device = choose_device(device_name)
    data_config = config["data"]
    length = int(round(float(data_config["target_fs"]) * float(data_config["duration_seconds"])))
    if int(config["model"]["s4_lmax"]) != length:
        raise ValueError("model.s4_lmax must equal the 10-s signal length")
    dataset = ExternalSignalDataset(data_config["root"], data_config["split"], length)
    train_config = config["train"]
    micro_batch_size = int(train_config["batch_size"])
    accumulation_steps = int(train_config.get("gradient_accumulation_steps", 1))
    if micro_batch_size < 1 or accumulation_steps < 1:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive")
    if len(dataset) < micro_batch_size:
        raise ValueError("Training dataset is smaller than one full micro-batch")
    loader = DataLoader(
        dataset,
        batch_size=micro_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=int(train_config.get("num_workers", 0)),
        generator=torch.Generator().manual_seed(seed),
    )
    model, util, diffusion = build_model(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_config["learning_rate"]))
    output_dir = project_path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    revision = official_revision(config["external_repo"])
    latest = output_dir / "latest.pt"
    iteration = 0
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        iteration = int(checkpoint.get("iteration", 0))
        del checkpoint

    metrics_path = output_dir / "metrics.csv"
    write_header = not metrics_path.exists() or iteration == 0
    loader_iterator = iter(loader)
    n_iters = int(train_config["n_iters"])
    checkpoint_interval = max(1, int(train_config.get("checkpoint_interval", 4000)))
    logging_interval = max(1, int(train_config.get("logging_interval", 100)))
    save_iteration_checkpoints = bool(train_config.get("save_iteration_checkpoints", True))
    running_losses: list[float] = []
    running_step_seconds: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(json.dumps({
        "event": "startup", "device": str(device), "seed": seed,
        "dataset_size": len(dataset), "micro_batch_size": micro_batch_size,
        "gradient_accumulation_steps": accumulation_steps,
        "effective_batch_size": micro_batch_size * accumulation_steps,
        "start_iteration": iteration, "target_optimizer_updates": n_iters,
    }), flush=True)
    with metrics_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["iteration", "loss"])
        if write_header:
            writer.writeheader()
        model.train()
        while iteration < n_iters:
            step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            update_loss = 0.0
            for _ in range(accumulation_steps):
                try:
                    audio = next(loader_iterator)
                except StopIteration:
                    loader_iterator = iter(loader)
                    audio = next(loader_iterator)
                audio = audio.to(device, non_blocking=True)
                loss = util.training_loss_label(
                    model,
                    nn.MSELoss(),
                    (audio, None),
                    diffusion,
                )
                loss_value = float(loss.detach().cpu())
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite loss before optimizer update {iteration + 1}")
                (loss / accumulation_steps).backward()
                update_loss += loss_value / accumulation_steps
                del loss, audio
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            iteration += 1
            running_losses.append(update_loss)
            running_step_seconds.append(time.perf_counter() - step_start)

            if iteration % logging_interval == 0 or iteration == n_iters:
                row = {"iteration": iteration, "loss": float(np.mean(running_losses))}
                writer.writerow(row)
                handle.flush()
                seconds_per_update = float(np.mean(running_step_seconds))
                print(json.dumps({
                    **row,
                    "seconds_per_update": seconds_per_update,
                    "eta_train_hours": (n_iters - iteration) * seconds_per_update / 3600,
                    "peak_cuda_allocated_gib": (
                        torch.cuda.max_memory_allocated(device) / 2**30
                        if device.type == "cuda" else None
                    ),
                    "peak_cuda_reserved_gib": (
                        torch.cuda.max_memory_reserved(device) / 2**30
                        if device.type == "cuda" else None
                    ),
                }), flush=True)
                running_losses.clear()
                running_step_seconds.clear()
            if iteration % checkpoint_interval == 0 or iteration == n_iters:
                _save_checkpoint(
                    latest, model, optimizer, config, iteration, revision
                )
                if save_iteration_checkpoints:
                    _save_checkpoint(
                        output_dir / f"iteration_{iteration}.pt",
                        model,
                        optimizer,
                        config,
                        iteration,
                        revision,
                    )

    (output_dir / "training_complete.json").write_text(
        json.dumps(
            {
                "iterations": n_iters,
                "seed": seed,
                "micro_batch_size": micro_batch_size,
                "gradient_accumulation_steps": accumulation_steps,
                "effective_batch_size": micro_batch_size * accumulation_steps,
                "checkpoint_selection": "final_fixed_budget",
                "official_repo": OFFICIAL_REPO_URL,
                "official_revision": revision,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def generate(
    config: dict[str, Any],
    checkpoint_path: Path | None,
    output_path: Path | None,
    device_name: str | None,
    num_samples: int | None,
) -> None:
    seed = int(config["seed"])
    seed_everything(seed)
    device = choose_device(device_name)
    data_config = config["data"]
    length = int(round(float(data_config["target_fs"]) * float(data_config["duration_seconds"])))
    output_dir = project_path(config["output_dir"])
    checkpoint_path = checkpoint_path or output_dir / "latest.pt"
    output_path = output_path or output_dir / "generated_afdb_matched.npz"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, util, diffusion = build_model(config, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    revision = str(checkpoint.get("official_revision", "unknown"))
    del checkpoint
    model.eval()
    generate_config = config.get("generate", {})
    number = int(num_samples or generate_config.get("num_samples", 2000))
    batch_size = int(generate_config.get("batch_size", 8))
    chunks: list[np.ndarray] = []
    for start in range(0, number, batch_size):
        size = min(batch_size, number - start)
        generated = util.sampling_label(
            model,
            (size, 1, length),
            diffusion,
            cond=None,
        )
        chunks.append(generated.detach().cpu().numpy())
        print(f"generated {start + size}/{number}", flush=True)
    signals = np.concatenate(chunks, axis=0)
    metadata = load_dataset_metadata(data_config["root"])
    save_unconditional_archive(
        output_path,
        signals,
        metadata["fs"],
        metadata["amplitude_scale_mv"],
        "SSSD-ECG",
        OFFICIAL_REPO_URL,
        revision,
        seed,
    )
    print(f"saved {number} SSSD-ECG samples to {Path(output_path).resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Official SSSD-ECG AF baseline adapter")
    parser.add_argument("action", choices=("train", "generate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = apply_overrides(load_yaml(args.config), args.set)
    config["external_repo"] = str(project_path(config["external_repo"]))
    if args.action == "train":
        train(config, args.device)
    else:
        generate(config, args.checkpoint, args.output, args.device, args.num_samples)


if __name__ == "__main__":
    main()
