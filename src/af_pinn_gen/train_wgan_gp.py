from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .baselines import (
    ConditionalWGANCritic,
    ConditionalWGANGenerator,
    gradient_penalty,
    validation_spectral_score,
)
from .config import apply_overrides, load_yaml
from .data.dataset import AFWindowDataset
from .utils import append_jsonl, choose_device, parameter_count, save_json, seed_everything


def _save_checkpoint(
    path: Path,
    generator: ConditionalWGANGenerator,
    critic: ConditionalWGANCritic,
    generator_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    epoch: int,
    best_validation: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generator": generator.state_dict(),
            "critic": critic.state_dict(),
            "generator_optimizer": generator_optimizer.state_dict(),
            "critic_optimizer": critic_optimizer.state_dict(),
            "config": config,
            "epoch": epoch,
            "best_validation": best_validation,
        },
        path,
    )


@torch.no_grad()
def _validation_score(
    generator: ConditionalWGANGenerator,
    dataset: AFWindowDataset,
    device: torch.device,
    seed: int,
    maximum: int,
    batch_size: int,
) -> float:
    count = min(maximum, len(dataset))
    real = torch.stack([dataset[index]["signal"] for index in range(count)]).to(device)
    conditions = torch.stack(
        [dataset[index]["condition"] for index in range(count)]
    ).to(device)
    random = torch.Generator(device=device).manual_seed(seed)
    generated_batches = []
    generator.eval()
    for start in range(0, count, batch_size):
        stop = min(count, start + batch_size)
        latent = torch.randn(
            stop - start,
            generator.latent_dim,
            generator=random,
            device=device,
        )
        generated_batches.append(generator(latent, conditions[start:stop]))
    generated = torch.cat(generated_batches, dim=0)
    score = validation_spectral_score(real, generated)
    generator.train()
    return score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a condition-matched 1-D WGAN-GP AF baseline"
    )
    parser.add_argument("--config", default="configs/comparison_wgan_gp.yaml")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = apply_overrides(load_yaml(args.config), args.overrides)
    seed = int(config["seed"])
    seed_everything(seed)
    device = choose_device(args.device)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(args.config).resolve(), output_dir / "source_config.yaml")
    with (output_dir / "effective_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    train_data = AFWindowDataset(config["data"]["root"], "train")
    validation_data = AFWindowDataset(config["data"]["root"], "val")
    model_config = config["model"]
    train_config = config["train"]
    length = int(train_data.num_samples)
    generator = ConditionalWGANGenerator(
        latent_dim=int(model_config["latent_dim"]),
        condition_dim=int(model_config.get("condition_dim", 5)),
        output_length=length,
        hidden_channels=int(model_config.get("generator_channels", 256)),
    ).to(device)
    critic = ConditionalWGANCritic(
        condition_dim=int(model_config.get("condition_dim", 5)),
        base_channels=int(model_config.get("critic_channels", 32)),
    ).to(device)
    learning_rate = float(train_config.get("learning_rate", 1e-4))
    betas = tuple(float(value) for value in train_config.get("betas", [0.0, 0.9]))
    generator_optimizer = torch.optim.Adam(
        generator.parameters(), lr=learning_rate, betas=betas
    )
    critic_optimizer = torch.optim.Adam(
        critic.parameters(), lr=learning_rate, betas=betas
    )
    loader = DataLoader(
        train_data,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=int(train_config.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    start_epoch = 0
    best_validation = float("inf")
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        generator.load_state_dict(checkpoint["generator"])
        critic.load_state_dict(checkpoint["critic"])
        generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_validation = float(checkpoint.get("best_validation", best_validation))

    print(
        f"device={device} generator_parameters={parameter_count(generator):,} "
        f"critic_parameters={parameter_count(critic):,} "
        f"train={len(train_data)} val={len(validation_data)}"
    )
    critic_steps = int(train_config.get("critic_steps", 5))
    gp_weight = float(train_config.get("gradient_penalty", 10.0))
    drift_weight = float(train_config.get("critic_drift", 1e-3))
    epochs = int(train_config["epochs"])
    latent_dim = int(model_config["latent_dim"])
    metrics_path = output_dir / "metrics.csv"
    global_step = start_epoch * max(len(loader), 1)

    for epoch in range(start_epoch, epochs):
        generator.train()
        critic.train()
        critic_losses: list[float] = []
        generator_losses: list[float] = []
        penalties: list[float] = []
        for batch in tqdm(loader, desc=f"wgan epoch {epoch + 1}", leave=False):
            real = batch["signal"].to(device, non_blocking=True)
            condition = batch["condition"].to(device, non_blocking=True)
            latent = torch.randn(real.shape[0], latent_dim, device=device)
            with torch.no_grad():
                generated = generator(latent, condition)

            critic_optimizer.zero_grad(set_to_none=True)
            real_score = critic(real, condition)
            generated_score = critic(generated, condition)
            penalty = gradient_penalty(critic, real, generated, condition)
            critic_loss = (
                generated_score.mean()
                - real_score.mean()
                + gp_weight * penalty
                + drift_weight * (real_score**2).mean()
            )
            critic_loss.backward()
            critic_optimizer.step()
            critic_losses.append(float(critic_loss.detach().cpu()))
            penalties.append(float(penalty.detach().cpu()))

            if global_step % critic_steps == 0:
                generator_optimizer.zero_grad(set_to_none=True)
                latent = torch.randn(real.shape[0], latent_dim, device=device)
                generated = generator(latent, condition)
                generator_loss = -critic(generated, condition).mean()
                generator_loss.backward()
                generator_optimizer.step()
                generator_losses.append(float(generator_loss.detach().cpu()))
            global_step += 1

        validation = _validation_score(
            generator,
            validation_data,
            device,
            seed + 100_000,
            int(train_config.get("validation_samples", 256)),
            int(train_config.get("validation_batch_size", 64)),
        )
        record = {
            "epoch": epoch + 1,
            "critic_loss": sum(critic_losses) / max(len(critic_losses), 1),
            "generator_loss": sum(generator_losses) / max(len(generator_losses), 1),
            "gradient_penalty": sum(penalties) / max(len(penalties), 1),
            "validation_spectral_score": validation,
        }
        append_jsonl(output_dir / "metrics.jsonl", record)
        new_file = not metrics_path.exists()
        with metrics_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if new_file:
                writer.writeheader()
            writer.writerow(record)
        validation_improved = validation < best_validation
        if validation_improved:
            best_validation = validation
        _save_checkpoint(
            output_dir / "latest.pt",
            generator,
            critic,
            generator_optimizer,
            critic_optimizer,
            config,
            epoch,
            best_validation,
        )
        if validation_improved:
            _save_checkpoint(
                output_dir / "best.pt",
                generator,
                critic,
                generator_optimizer,
                critic_optimizer,
                config,
                epoch,
                best_validation,
            )
        print(
            f"epoch={epoch + 1:03d} critic={record['critic_loss']:.4f} "
            f"generator={record['generator_loss']:.4f} "
            f"gp={record['gradient_penalty']:.4f} val={validation:.4f}"
        )

    save_json(
        output_dir / "training_complete.json",
        {"epochs": epochs, "best_validation": best_validation},
    )


if __name__ == "__main__":
    main()
