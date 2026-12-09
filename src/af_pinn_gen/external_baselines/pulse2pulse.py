from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import autograd, nn
from torch.utils.data import DataLoader

from af_pinn_gen.baselines import validation_spectral_score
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


OFFICIAL_REPO_URL = "https://github.com/vlbthambawita/Pulse2Pulse"


def _critic_flattened_size(critic: nn.Module, length: int, device: torch.device) -> int:
    original = critic.fc1
    critic.fc1 = nn.Identity()
    try:
        with torch.no_grad():
            flattened = critic(torch.zeros(2, critic.num_channels, length, device=device))
        return int(flattened.shape[1])
    finally:
        critic.fc1 = original


def build_models(
    config: dict[str, Any],
    length: int,
    device: torch.device,
) -> tuple[nn.Module, nn.Module]:
    official = import_official_module(
        config["external_repo"],
        "",
        "models.pulse2pulse",
    )
    model_config = config["model"]
    channels = int(model_config.get("num_channels", 1))
    if channels != 1:
        raise ValueError("This paper protocol requires exactly one ECG channel")
    generator = official.WaveGANGenerator(
        model_size=int(model_config["model_size"]),
        ngpus=1,
        num_channels=channels,
        upsample=bool(model_config.get("upsample", True)),
    ).to(device)
    critic = official.WaveGANDiscriminator(
        model_size=int(model_config["model_size"]),
        ngpus=1,
        num_channels=channels,
    ).to(device)

    flattened = _critic_flattened_size(critic, length, device)
    critic.fc1 = nn.Linear(flattened, 1).to(device)
    nn.init.kaiming_normal_(critic.fc1.weight)
    nn.init.zeros_(critic.fc1.bias)

    with torch.no_grad():
        output = generator(torch.zeros(2, channels, length, device=device))
    if output.shape != (2, channels, length):
        raise ValueError(
            "Official Pulse2Pulse generator is incompatible with the requested "
            f"length: expected {(2, channels, length)}, got {tuple(output.shape)}"
        )
    return generator, critic


def _gradient_penalty(
    critic: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    alpha = torch.rand(real.shape[0], 1, 1, device=real.device)
    interpolated = alpha * real + (1.0 - alpha) * fake
    interpolated.requires_grad_(True)
    score = critic(interpolated)
    gradient = autograd.grad(
        outputs=score.sum(),
        inputs=interpolated,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    norm = gradient.flatten(1).norm(2, dim=1)
    return float(weight) * ((norm - 1.0) ** 2).mean()


@torch.no_grad()
def _validation_score(
    generator: nn.Module,
    dataset: ExternalSignalDataset,
    device: torch.device,
    seed: int,
    maximum: int,
    batch_size: int,
    length: int,
) -> float:
    """Deterministic validation-only score for checkpoint selection."""
    count = min(int(maximum), len(dataset))
    if count <= 0:
        raise ValueError("Validation dataset must contain at least one signal")
    real = torch.stack([dataset[index] for index in range(count)]).to(device)
    random = torch.Generator(device=device).manual_seed(int(seed))
    generated_batches: list[torch.Tensor] = []
    was_training = generator.training
    generator.eval()
    for start in range(0, count, int(batch_size)):
        size = min(int(batch_size), count - start)
        noise = 2.0 * torch.rand(
            size,
            1,
            length,
            generator=random,
            device=device,
        ) - 1.0
        generated_batches.append(generator(noise))
    generated = torch.cat(generated_batches, dim=0)
    score = validation_spectral_score(real, generated)
    if was_training:
        generator.train()
    return score


def _save_checkpoint(
    path: Path,
    generator: nn.Module,
    critic: nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    config: dict[str, Any],
    epoch: int,
    revision: str,
    best_validation: float,
    best_epoch: int | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "optimizer_g_state_dict": optimizer_g.state_dict(),
            "optimizer_d_state_dict": optimizer_d.state_dict(),
            "config": config,
            "epoch": int(epoch),
            "best_validation": float(best_validation),
            "best_epoch": None if best_epoch is None else int(best_epoch),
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
    dataset = ExternalSignalDataset(data_config["root"], data_config["split"], length)
    validation_dataset = ExternalSignalDataset(
        data_config["root"],
        data_config.get("validation_split", "val"),
        length,
    )
    train_config = config["train"]
    max_batches_value = train_config.get("max_batches")
    max_batches = None if max_batches_value is None else int(max_batches_value)
    if max_batches is not None and max_batches <= 0:
        raise ValueError("train.max_batches must be positive or null")
    logging_interval = max(1, int(train_config.get("logging_interval", 50)))
    print(
        json.dumps(
            {
                "event": "startup",
                "device": str(device),
                "cuda_available": bool(torch.cuda.is_available()),
                "dataset_size": len(dataset),
                "validation_dataset_size": len(validation_dataset),
                "signal_length": length,
                "batch_size": int(train_config["batch_size"]),
                "max_batches": max_batches,
            }
        ),
        flush=True,
    )
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=int(train_config.get("num_workers", 0)),
        generator=loader_generator,
    )
    generator, critic = build_models(config, length, device)
    betas = tuple(float(value) for value in train_config.get("betas", [0.5, 0.9]))
    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=float(train_config["learning_rate"]),
        betas=betas,
    )
    optimizer_d = torch.optim.Adam(
        critic.parameters(),
        lr=float(train_config["learning_rate"]),
        betas=betas,
    )
    output_dir = project_path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    revision = official_revision(config["external_repo"])
    metrics_path = output_dir / "metrics.csv"
    start_epoch = 0
    best_validation = float("inf")
    best_epoch: int | None = None
    latest = output_dir / "latest.pt"
    if latest.exists():
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        generator.load_state_dict(checkpoint["generator_state_dict"])
        critic.load_state_dict(checkpoint["critic_state_dict"])
        optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
        optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0))
        best_validation = float(checkpoint.get("best_validation", best_validation))
        checkpoint_best_epoch = checkpoint.get("best_epoch")
        best_epoch = (
            None if checkpoint_best_epoch is None else int(checkpoint_best_epoch)
        )

    metrics_mode = "a" if start_epoch > 0 else "w"
    write_header = start_epoch == 0 or not metrics_path.exists()
    with metrics_path.open(metrics_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "critic_loss",
                "generator_loss",
                "gradient_penalty",
                "validation_spectral_score",
            ],
        )
        if write_header:
            writer.writeheader()
        critic_steps = max(1, int(train_config.get("critic_steps", 5)))
        epochs = int(train_config["epochs"])
        checkpoint_interval = max(1, int(train_config.get("checkpoint_interval", 25)))
        save_epoch_checkpoints = bool(
            train_config.get("save_epoch_checkpoints", False)
        )
        validation_interval = max(1, int(train_config.get("validation_interval", 10)))
        validation_samples = max(1, int(train_config.get("validation_samples", 256)))
        validation_batch_size = max(
            1, int(train_config.get("validation_batch_size", 64))
        )
        early_stopping_patience = max(
            0, int(train_config.get("early_stopping_patience", 0))
        )
        early_stopping_min_delta = max(
            0.0, float(train_config.get("early_stopping_min_delta", 0.0))
        )
        completed_epoch = start_epoch
        stopped_early = False
        for epoch in range(start_epoch + 1, epochs + 1):
            generator.train()
            critic.train()
            critic_losses: list[float] = []
            generator_losses: list[float] = []
            penalties: list[float] = []
            for batch_index, real in enumerate(loader):
                real = real.to(device, non_blocking=True)
                batch_size = real.shape[0]

                optimizer_d.zero_grad(set_to_none=True)
                noise = torch.empty_like(real).uniform_(-1.0, 1.0)
                with torch.no_grad():
                    fake = generator(noise)
                penalty = _gradient_penalty(
                    critic,
                    real,
                    fake,
                    float(train_config.get("gradient_penalty", 10.0)),
                )
                critic_loss = critic(fake).mean() - critic(real).mean() + penalty
                critic_loss.backward()
                optimizer_d.step()
                critic_losses.append(float(critic_loss.detach().cpu()))
                penalties.append(float(penalty.detach().cpu()))

                if (batch_index + 1) % critic_steps == 0:
                    optimizer_g.zero_grad(set_to_none=True)
                    noise = torch.empty(
                        batch_size, 1, length, device=device
                    ).uniform_(-1.0, 1.0)
                    generated = generator(noise)
                    generator_loss = -critic(generated).mean()
                    generator_loss.backward()
                    optimizer_g.step()
                    generator_losses.append(float(generator_loss.detach().cpu()))

                completed_batches = batch_index + 1
                if completed_batches % logging_interval == 0:
                    print(
                        json.dumps(
                            {
                                "event": "batch",
                                "epoch": epoch,
                                "batch": completed_batches,
                                "critic_loss": critic_losses[-1],
                                "gradient_penalty": penalties[-1],
                                "generator_loss": (
                                    generator_losses[-1] if generator_losses else None
                                ),
                            }
                        ),
                        flush=True,
                    )
                if max_batches is not None and completed_batches >= max_batches:
                    break

            should_validate = epoch % validation_interval == 0 or epoch == epochs
            validation_score: float | None = None
            validation_improved = False
            if should_validate:
                validation_score = _validation_score(
                    generator,
                    validation_dataset,
                    device,
                    seed + 100_000,
                    validation_samples,
                    validation_batch_size,
                    length,
                )
                validation_improved = (
                    validation_score < best_validation - early_stopping_min_delta
                )
                if validation_improved:
                    best_validation = validation_score
                    best_epoch = epoch

            row = {
                "epoch": epoch,
                "critic_loss": float(np.mean(critic_losses)),
                "generator_loss": (
                    float(np.mean(generator_losses)) if generator_losses else None
                ),
                "gradient_penalty": float(np.mean(penalties)),
                "validation_spectral_score": validation_score,
            }
            writer.writerow(row)
            handle.flush()
            print(json.dumps(row), flush=True)
            completed_epoch = epoch
            if validation_improved:
                _save_checkpoint(
                    output_dir / "best.pt",
                    generator,
                    critic,
                    optimizer_g,
                    optimizer_d,
                    config,
                    epoch,
                    revision,
                    best_validation,
                    best_epoch,
                )
                print(
                    json.dumps(
                        {
                            "event": "best_checkpoint",
                            "epoch": epoch,
                            "validation_spectral_score": best_validation,
                            "path": str((output_dir / "best.pt").resolve()),
                        }
                    ),
                    flush=True,
                )

            if (
                epoch % checkpoint_interval == 0
                or epoch == epochs
                or should_validate
            ):
                _save_checkpoint(
                    latest,
                    generator,
                    critic,
                    optimizer_g,
                    optimizer_d,
                    config,
                    epoch,
                    revision,
                    best_validation,
                    best_epoch,
                )

            if save_epoch_checkpoints and (
                epoch % checkpoint_interval == 0 or epoch == epochs
            ):
                _save_checkpoint(
                    output_dir / f"epoch_{epoch}.pt",
                    generator,
                    critic,
                    optimizer_g,
                    optimizer_d,
                    config,
                    epoch,
                    revision,
                    best_validation,
                    best_epoch,
                )

            if (
                should_validate
                and early_stopping_patience > 0
                and best_epoch is not None
                and epoch - best_epoch >= early_stopping_patience
            ):
                stopped_early = True
                print(
                    json.dumps(
                        {
                            "event": "early_stopping",
                            "epoch": epoch,
                            "best_epoch": best_epoch,
                            "best_validation": best_validation,
                            "patience_epochs": early_stopping_patience,
                        }
                    ),
                    flush=True,
                )
                break

    (output_dir / "training_complete.json").write_text(
        json.dumps(
            {
                "requested_epochs": int(train_config["epochs"]),
                "completed_epochs": completed_epoch,
                "stopped_early": stopped_early,
                "best_epoch": best_epoch,
                "best_validation": best_validation,
                "validation_metric": "spectral_plus_moments",
                "seed": seed,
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
    if checkpoint_path is None:
        best = output_dir / "best.pt"
        checkpoint_path = best if best.exists() else output_dir / "latest.pt"
    output_path = output_path or output_dir / "generated_afdb_matched.npz"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    generator, _ = build_models(config, length, device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.eval()
    generate_config = config.get("generate", {})
    number = int(num_samples or generate_config.get("num_samples", 2000))
    batch_size = int(generate_config.get("batch_size", 64))
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, number, batch_size):
            size = min(batch_size, number - start)
            noise = torch.empty(size, 1, length, device=device).uniform_(-1.0, 1.0)
            chunks.append(generator(noise).detach().cpu().numpy())
    signals = np.concatenate(chunks, axis=0)
    metadata = load_dataset_metadata(data_config["root"])
    save_unconditional_archive(
        output_path,
        signals,
        metadata["fs"],
        metadata["amplitude_scale_mv"],
        "Pulse2Pulse",
        OFFICIAL_REPO_URL,
        str(checkpoint.get("official_revision", "unknown")),
        seed,
    )
    print(f"saved {number} Pulse2Pulse samples to {Path(output_path).resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Official Pulse2Pulse AF baseline adapter")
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

