from __future__ import annotations

import gc
import itertools
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .data import Windows, check_record_overlap, metadata, sample_conditions
from .ecgsyn import generate_af_ecgsyn
from .models import LABELS, ROOT, build_models, parameter_counts, verify_vendor


MODELS = tuple(LABELS)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        # Leave binary/PTX compatibility checks to PyTorch; a newer GPU may run
        # correctly even when its exact SM identifier is not listed in the wheel.
        return torch.device("cuda")
    if requested == "cuda":
        raise RuntimeError("CUDA unavailable. Activate the existing CUDA-enabled server environment, or use --device cpu.")
    return torch.device("cpu")


def configure_threads(settings: dict):
    torch.set_num_threads(int(settings["threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    # Fixed input shapes and predictable allocation across server GPU models.
    torch.backends.cudnn.benchmark = False


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def atomic_save(value: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(cpu_tree(value), temporary)
    os.replace(temporary, path)


def write_json(value: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def make_optimizers(name: str, models: dict, learning_rate: float) -> dict:
    betas = (0.5, 0.9) if name == "pulse2pulse" else (0.0, 0.9)
    if name in ("wgan_gp", "pulse2pulse"):
        return {key: torch.optim.Adam(model.parameters(), lr=learning_rate, betas=betas)
                for key, model in models.items()}
    return {"model": torch.optim.Adam(models["model"].parameters(), lr=learning_rate)}


def critic_output(name, critic, signal, condition):
    return critic(signal, condition) if name == "wgan_gp" else critic(signal)


def gan_output(name, generator, condition, length):
    if name == "wgan_gp":
        latent = torch.randn(len(condition), generator.latent_dim, device=condition.device)
        return generator(latent, condition)
    latent = torch.empty(len(condition), 1, length, device=condition.device).uniform_(-1, 1)
    return generator(latent)


def gp_loss(name, critic, real, fake, condition):
    # Keep WGAN-GP double derivatives in float32 for numerical stability.
    alpha = torch.rand(len(real), 1, 1, device=real.device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    scores = critic_output(name, critic, interpolated, condition)
    gradients = torch.autograd.grad(scores.sum(), interpolated, create_graph=True)[0]
    return (gradients.flatten(1).norm(2, dim=1) - 1).square().mean()


def reconstruction_loss(real, reconstructed):
    loss = F.l1_loss(reconstructed, real)
    spectral = real.new_zeros(())
    for n_fft in (64, 128, 256, 512):
        window = torch.hann_window(n_fft, device=real.device)
        ref = torch.stft(real[:, 0], n_fft, hop_length=n_fft // 4, window=window, return_complex=True).abs()
        pred = torch.stft(reconstructed[:, 0], n_fft, hop_length=n_fft // 4, window=window, return_complex=True).abs()
        convergence = torch.linalg.vector_norm(pred - ref) / torch.linalg.vector_norm(ref).clamp_min(1e-6)
        spectral = spectral + convergence + F.l1_loss(pred.clamp_min(1e-5).log(), ref.clamp_min(1e-5).log())
    return loss + 0.5 * spectral / 4


def noise_schedule(settings, device):
    beta = torch.linspace(1e-4, 0.02, settings["diffusion_steps"], device=device)
    alpha = 1 - beta
    return beta, alpha, torch.cumprod(alpha, 0)


def finite_backward(loss, denominator):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss; checkpoint was not overwritten.")
    (loss / denominator).backward()


def train_update(name, models, optimizers, batches, settings, device, step, epoch):
    """One optimizer update; the final partial accumulation uses its actual size."""
    denominator, logged = len(batches), []
    if name in ("cvae", "sssd_ecg"):
        model, optimizer = models["model"], optimizers["model"]
        optimizer.zero_grad(set_to_none=True)
        schedule = noise_schedule(settings, device) if name == "sssd_ecg" else None
        for real_cpu, condition_cpu in batches:
            real, condition = real_cpu.to(device), condition_cpu.to(device)
            if name == "cvae":
                estimate, mean, logvar = model(real, condition)
                kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).mean()
                loss = reconstruction_loss(real, estimate) + settings["kl_weight"] * min(1.0, epoch / 10) * kl
            else:
                _, _, alpha_bar = schedule
                steps = torch.randint(len(alpha_bar), (len(real),), device=device)
                noise = torch.randn_like(real)
                scale = alpha_bar[steps, None, None]
                noisy = scale.sqrt() * real + (1 - scale).sqrt() * noise
                loss = F.mse_loss(model(noisy, steps), noise)
            finite_backward(loss, denominator)
            logged.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        return {"loss": float(np.mean(logged)), "grad_norm": float(norm)}

    generator, critic = models["generator"], models["critic"]
    optimizer_g, optimizer_d = optimizers["generator"], optimizers["critic"]
    critic.requires_grad_(True)
    optimizer_d.zero_grad(set_to_none=True)
    for real_cpu, condition_cpu in batches:
        real, condition = real_cpu.to(device), condition_cpu.to(device)
        with torch.no_grad():
            generated = gan_output(name, generator, condition, settings["length"])
        real_score = critic_output(name, critic, real, condition)
        fake_score = critic_output(name, critic, generated, condition)
        penalty = gp_loss(name, critic, real, generated, condition)
        loss = fake_score.mean() - real_score.mean() + settings["gradient_penalty"] * penalty
        if name == "wgan_gp":
            loss = loss + 0.001 * real_score.square().mean()
        finite_backward(loss, denominator)
        logged.append(float(loss.detach()))
    optimizer_d.step()
    output = {"critic_loss": float(np.mean(logged))}
    if step % settings[name]["critic_steps"] == 0:
        critic.requires_grad_(False)
        optimizer_g.zero_grad(set_to_none=True)
        values = []
        for _, condition_cpu in batches:
            condition = condition_cpu.to(device)
            generated = gan_output(name, generator, condition, settings["length"])
            loss = -critic_output(name, critic, generated, condition).mean()
            finite_backward(loss, denominator)
            values.append(float(loss.detach()))
        optimizer_g.step()
        critic.requires_grad_(True)
        output["generator_loss"] = float(np.mean(values))
    return output


@torch.no_grad()
def validation(name, models, dataset, settings, device, seed):
    # Save/restore global RNGs so validation does not change the training stream.
    saved = rng_state()
    seed_all(seed + 100_000)
    for model in models.values():
        model.eval()
    number = min(settings["validation_samples"], len(dataset))
    loader = DataLoader(Subset(dataset, range(number)), batch_size=settings[name]["micro_batch"],
                        shuffle=False, num_workers=0)
    total, count = 0.0, 0
    try:
        for real_cpu, condition_cpu in loader:
            real, condition = real_cpu.to(device), condition_cpu.to(device)
            if name == "sssd_ecg":
                _, _, alpha_bar = noise_schedule(settings, device)
                steps = torch.randint(len(alpha_bar), (len(real),), device=device)
                noise = torch.randn_like(real)
                scale = alpha_bar[steps, None, None]
                generated = models["model"](scale.sqrt() * real + (1 - scale).sqrt() * noise, steps)
                score = F.mse_loss(generated, noise)
            else:
                if name == "cvae":
                    decoder = models["model"].decoder
                    generated = decoder(torch.randn(len(real), decoder.latent_dim, device=device), condition)
                else:
                    generated = gan_output(name, models["generator"], condition, settings["length"])
                ref = torch.log1p(torch.fft.rfft(real).abs()).mean(0)
                pred = torch.log1p(torch.fft.rfft(generated).abs()).mean(0)
                score = F.l1_loss(pred, ref) + (generated.mean() - real.mean()).abs()
                score = score + (generated.std(unbiased=False) - real.std(unbiased=False)).abs()
            total += float(score) * len(real)
            count += len(real)
    finally:
        restore_rng(saved)
    result = total / count
    if not math.isfinite(result):
        raise FloatingPointError("Non-finite validation score")
    return result


def training(name, settings, profile, args, device):
    if name == "ecgsyn":
        print("Modified AF-ECGSYN has no fitted weights; use the generate command.", flush=True)
        return
    seed_all(args.seed)
    conditional = name in ("cvae", "wgan_gp")
    root = args.data_root.resolve()
    check_record_overlap(root)
    train_data = Windows(root, "train", settings, conditional)
    val_data = Windows(root, "val", settings, conditional)
    config = {"format_version": 1, "model": name, "model_name": LABELS[name], "profile": profile,
              "settings": settings, "seed": args.seed, "data_root": str(root),
              "data_signature": {**train_data.meta, "train_windows": len(train_data), "val_windows": len(val_data)}}
    if name in ("pulse2pulse", "sssd_ecg"):
        config["upstream"] = verify_vendor(name)
    directory = args.output_root.resolve() / name / f"seed_{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / "latest.pt"
    if latest.exists() and not args.resume:
        raise FileExistsError(f"{latest} exists. Use --resume or choose another --output-root.")
    models = {key: model.to(device) for key, model in build_models(name, settings).items()}
    optimizers = make_optimizers(name, models, settings[name]["learning_rate"])
    start_epoch, step, best, stale = 0, 0, float("inf"), 0
    if args.resume:
        if not latest.exists():
            raise FileNotFoundError(f"No resume checkpoint: {latest}")
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        old = checkpoint["config"]
        # Epoch budget may be extended; architecture and training semantics may not change silently.
        previous_settings = json.loads(json.dumps(old["settings"]))
        current_settings = json.loads(json.dumps(settings))
        previous_settings[name].pop("epochs", None)
        current_settings[name].pop("epochs", None)
        if (old["model"] != name or old["seed"] != args.seed or previous_settings != current_settings
                or old["data_signature"] != config["data_signature"]
                or old.get("upstream") != config.get("upstream")):
            raise ValueError("Resume settings/data differ from the checkpoint; use a new output root.")
        for key, model in models.items():
            model.load_state_dict(checkpoint["models"][key])
            optimizers[key].load_state_dict(checkpoint["optimizers"][key])
        start_epoch, step = checkpoint["epoch"], checkpoint["step"]
        best, stale = checkpoint["best_validation"], checkpoint["stale_epochs"]
        restore_rng(checkpoint["rng"])
    write_json(config, directory / "effective_config.json")
    report = {"event": "startup", "model": LABELS[name], "device": str(device), "profile": profile,
              "parameters": parameter_counts(models), "train": len(train_data), "val": len(val_data),
              "micro_batch": settings[name]["micro_batch"], "accumulation": settings[name]["accumulation"],
              "effective_batch_upper_bound": settings[name]["micro_batch"] * settings[name]["accumulation"]}
    print(json.dumps(report), flush=True)
    write_json(report, directory / "hardware_and_model.json")
    loader = DataLoader(train_data, batch_size=settings[name]["micro_batch"], shuffle=True,
                        num_workers=0, pin_memory=False, drop_last=False)
    path = directory / "metrics.jsonl"
    completed_epoch = start_epoch
    for epoch in range(start_epoch + 1, settings[name]["epochs"] + 1):
        for model in models.values():
            model.train()
        started, rows = time.perf_counter(), []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        iterator = iter(loader)
        limit = settings[name].get("steps_per_epoch")
        # For SSSD the iteration budget counts optimizer updates. For other
        # models, no cap means one complete pass through the same train split.
        update_number = 0
        while limit is None or update_number < limit:
            batches = list(itertools.islice(iterator, settings[name]["accumulation"]))
            if not batches:
                if name == "sssd_ecg" and limit is not None:
                    iterator = iter(loader)
                    continue
                break
            step += 1
            update_number += 1
            rows.append(train_update(name, models, optimizers, batches, settings, device, step, epoch))
            if update_number % 25 == 0:
                print(json.dumps({"epoch": epoch, "update": update_number, "total_updates": step,
                                  **rows[-1]}), flush=True)
        score = validation(name, models, val_data, settings, device, args.seed)
        if score < best:
            best, stale, improved = score, 0, True
        else:
            stale, improved = stale + 1, False
        elapsed = time.perf_counter() - started
        row = {"epoch": epoch, "updates": step, "validation_score": score, "best_validation": best,
               "epoch_seconds": elapsed, "seconds_per_update_with_validation": elapsed / max(update_number, 1),
               "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None}
        for key in set().union(*(value.keys() for value in rows)):
            row[key] = float(np.mean([value[key] for value in rows if key in value]))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        state = {"config": config, "models": {k: m.state_dict() for k, m in models.items()},
                 "epoch": epoch, "step": step, "best_validation": best}
        if improved:
            atomic_save(state, directory / "best.pt")
        atomic_save({**state, "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
                     "stale_epochs": stale, "rng": rng_state()}, latest)
        completed_epoch = epoch
        # SSSD follows its explicit fixed-update budget; validation is logged,
        # but sampling uses the final checkpoint unless explicitly requested.
        if name != "sssd_ecg" and stale >= settings["patience"]:
            print(f"Early stopping at epoch {epoch} after {stale} validation checks.", flush=True)
            break
    write_json({"model": name, "model_name": LABELS[name], "profile": profile, "seed": args.seed,
                "completed_epochs": completed_epoch, "target_epochs": settings[name]["epochs"],
                "updates": step, "best_validation": best,
                "stopping_reason": "budget_complete" if completed_epoch >= settings[name]["epochs"] else "early_stopping",
                "generation_checkpoint": "latest.pt" if name == "sssd_ecg" else "best.pt"},
               directory / "training_complete.json")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def ddpm_sample(model, size, settings, device):
    beta, alpha, alpha_bar = noise_schedule(settings, device)
    value = torch.randn(size, 1, settings["length"], device=device)
    for step in range(len(beta) - 1, -1, -1):
        steps = torch.full((size,), step, device=device, dtype=torch.long)
        estimate = model(value, steps)
        value = (value - beta[step] / (1 - alpha_bar[step]).sqrt() * estimate) / alpha[step].sqrt()
        if step:
            variance = beta[step] * (1 - alpha_bar[step - 1]) / (1 - alpha_bar[step])
            value = value + variance.sqrt() * torch.randn_like(value)
    return value


@torch.no_grad()
def generation(name, settings, profile, args, device):
    directory = args.output_root.resolve() / name / f"seed_{args.seed}"
    filename = "generated_afdb_matched.npz" if args.protocol == "matched" else "generated_train_prior.npz"
    output_path = directory / filename
    if output_path.exists() and not args.overwrite_generated:
        raise FileExistsError(f"{output_path} exists. Use --overwrite-generated to replace it.")
    conditional = name in ("ecgsyn", "cvae", "wgan_gp")
    if name != "ecgsyn":
        checkpoint_name = args.checkpoint or ("latest.pt" if name == "sssd_ecg" else "best.pt")
        checkpoint_path = Path(checkpoint_name)
        if not checkpoint_path.is_absolute():
            checkpoint_path = directory / checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        if config["model"] != name or config["seed"] != args.seed or config["profile"] != profile:
            raise ValueError("Requested model/seed/profile differs from the checkpoint")
        settings = config["settings"]
        models = {key: model.to(device) for key, model in build_models(name, settings).items()
                  if key != "critic"}
        for key, model in models.items():
            model.load_state_dict(checkpoint["models"][key])
            model.eval()
        del checkpoint
    else:
        models = {}
    seed_all(args.seed + 200_000)
    condition_values = physical = indices = None
    if conditional:
        if args.protocol == "matched":
            if args.condition_root is None:
                raise ValueError("--protocol matched requires --condition-root (AFDB), not the train root")
            root, split, replace = args.condition_root.resolve(), "external", False
        else:
            root, split, replace = args.data_root.resolve(), "train", True
        condition_values, physical, indices = sample_conditions(root, split, args.num_samples, args.seed,
                                                                 settings, replace)
    else:
        root, split = None, None
    directory.mkdir(parents=True, exist_ok=True)
    generated = np.empty((args.num_samples, settings["length"]), dtype=np.float32)
    print(json.dumps({"event": "generation_start", "model": LABELS[name], "profile": profile,
                      "num_samples": args.num_samples, "batch_size": args.sample_batch_size,
                      "diffusion_steps": settings["diffusion_steps"] if name == "sssd_ecg" else None,
                      "protocol": args.protocol if conditional else "unconditional_af"}), flush=True)
    started = time.perf_counter()
    for start in range(0, args.num_samples, args.sample_batch_size):
        stop = min(args.num_samples, start + args.sample_batch_size)
        if name == "ecgsyn":
            targets = physical[start:stop]
            values = generate_af_ecgsyn(stop - start, fs=settings["sampling_rate"],
                       mean_hr=targets[:, 0], rr_cv=targets[:, 1], fwave_hz=targets[:, 2],
                       amplitude_mv=targets[:, 3], noise_mv=targets[:, 4],
                       amplitude_scale_mv=settings["amplitude_scale_mv"], seed=args.seed + start)
        else:
            condition = (torch.from_numpy(condition_values[start:stop]).to(device) if conditional
                         else torch.zeros(stop - start, 5, device=device))
            if name == "sssd_ecg":
                value = ddpm_sample(models["model"], stop - start, settings, device)
            elif name == "cvae":
                decoder = models["model"].decoder
                value = decoder(torch.randn(stop - start, decoder.latent_dim, device=device), condition)
            else:
                value = gan_output(name, models["generator"], condition, settings["length"])
            values = value[:, 0].cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite generated signal; no archive was saved")
        generated[start:stop] = values
        elapsed = time.perf_counter() - started
        print(json.dumps({"generated": stop, "total": args.num_samples,
                          "elapsed_seconds": elapsed,
                          "estimated_remaining_seconds": elapsed / stop * (args.num_samples - stop)}), flush=True)
    protocol = args.protocol if conditional else "unconditional_af"
    payload = {"signals": generated, "fs": np.asarray(settings["sampling_rate"]),
               "amplitude_scale_mv": np.asarray(settings["amplitude_scale_mv"]),
               "model_name": np.asarray(LABELS[name]), "profile": np.asarray(profile),
               "conditioning": np.asarray(protocol), "seed": np.asarray(args.seed),
               "sampling_batch_size": np.asarray(args.sample_batch_size),
               "sampling_method": np.asarray("DDPM" if name == "sssd_ecg" else name),
               "sampling_diffusion_steps": np.asarray(settings["diffusion_steps"] if name == "sssd_ecg" else 0),
               "generation_seed_rule": np.asarray("base_seed_plus_chunk_start" if name == "ecgsyn" else "base_seed_plus_200000"),
               "config_json": np.asarray(json.dumps(settings, sort_keys=True))}
    if conditional:
        payload.update(conditions=condition_values, conditions_physical=physical, condition_indices=indices,
                       condition_root=np.asarray(str(root)), condition_split=np.asarray(split))
    if name in ("pulse2pulse", "sssd_ecg"):
        source = verify_vendor(name)
        payload.update(official_repo=np.asarray("https://github.com/" + source["repo"]),
                       official_revision=np.asarray(source["commit"]))
    if output_path.exists() and not args.overwrite_generated:
        raise FileExistsError(f"{output_path} exists. Use --overwrite-generated to replace it.")
    np.savez_compressed(output_path, **payload)
    print(f"Saved {output_path}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
