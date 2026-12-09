"""Server CLI for the lightweight baselines in the existing research project."""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import platform
import shutil
import sys
import time


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[2]
PROFILES_PATH = PROJECT_ROOT / "configs/server_lite_baselines.json"
NAMES = ("ecgsyn", "cvae", "wgan_gp", "pulse2pulse", "sssd_ecg")


def parser():
    result = argparse.ArgumentParser(description="Five lightweight AF baselines in the original server project")
    result.add_argument("action", choices=("doctor", "smoke", "benchmark", "train", "generate"))
    result.add_argument("--model", choices=(*NAMES, "all"), default="all")
    result.add_argument("--profile", choices=("server_lite", "server_tiny"), default="server_lite")
    result.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    result.add_argument("--seeds", "--seed", nargs="+", type=int, default=[42])
    result.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/ltafdb")
    result.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "runs/server_lite_baselines")
    result.add_argument("--condition-root", type=Path)
    result.add_argument("--protocol", choices=("train-prior", "matched"), default="train-prior")
    result.add_argument("--num-samples", type=int, default=2000)
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--checkpoint", help="Generation only: filename within seed directory, or absolute path")
    result.add_argument("--overwrite-generated", action="store_true")
    result.add_argument("--resume", action="store_true")
    result.add_argument("--micro-batch", type=int)
    result.add_argument("--accumulation", type=int)
    result.add_argument("--epochs", type=int)
    result.add_argument("--steps-per-epoch", type=int, help="Explicit optimizer-update cap, saved in experiment config")
    result.add_argument("--critic-steps", type=int)
    result.add_argument("--threads", type=int)
    result.add_argument("--benchmark-updates", type=int, default=3)
    result.add_argument("--benchmark-batch", type=int, default=1)
    return result


def doctor(args):
    report = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "package_root": str(ROOT), "disk_free_gib": shutil.disk_usage(ROOT).free / 2**30}
    try:
        import torch
        report.update(torch=torch.__version__, cuda_available=torch.cuda.is_available(),
                      cuda_build=torch.version.cuda)
        if torch.cuda.is_available():
            info = torch.cuda.get_device_properties(0)
            report.update(gpu=info.name, vram_mib=info.total_memory / 2**20,
                          compute_capability=list(torch.cuda.get_device_capability()),
                          supported_architectures=torch.cuda.get_arch_list())
    except ImportError:
        report["torch"] = "missing; activate the original af_pinn environment"
    report["training_files"] = {str(args.data_root / relative): (args.data_root / relative).exists()
        for relative in ("manifest.json", "train/signals.npy", "train/conditions.npy",
                         "val/signals.npy", "val/conditions.npy")}
    manifest = ROOT / "vendor/manifest.json"
    report["pinned_upstream_sources_present"] = manifest.exists()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def smoke_or_benchmark(args, settings, names, device):
    import numpy as np
    import torch
    from af_pinn_gen.lite_baselines.engine import (ddpm_sample, gan_output, make_optimizers, seed_all,
                                      train_update, write_json)
    from af_pinn_gen.lite_baselines.ecgsyn import generate_af_ecgsyn
    from af_pinn_gen.lite_baselines.models import LABELS, build_models, parameter_counts
    reports = []
    for name in names:
        seed_all(args.seeds[0])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        if name == "ecgsyn":
            output = generate_af_ecgsyn(2, seed=args.seeds[0])
            assert output.shape == (2, 2500) and np.isfinite(output).all()
            report = {"model": LABELS[name], "parameters": 0, "device": "cpu", "passed": True}
        else:
            models = {key: model.to(device) for key, model in build_models(name, settings).items()}
            optimizers = make_optimizers(name, models, settings[name]["learning_rate"])
            batch = args.benchmark_batch
            real = torch.randn(batch, 1, settings["length"]) * 0.1
            condition = torch.rand(batch, 5)
            times = []
            # Two updates ensure the zero-initialized SSSD output layer no longer
            # blocks gradients to the S4 network during the second backward pass.
            updates = 2 if args.action == "smoke" else args.benchmark_updates
            for index in range(updates):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tick = time.perf_counter()
                step = (index + 1) * settings[name].get("critic_steps", 1)
                train_update(name, models, optimizers, [(real, condition)], settings, device, step, 1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - tick)
            gradients = [p.grad for model in models.values() for p in model.parameters() if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise FloatingPointError(f"Invalid backward pass in {name}")
            for model in models.values():
                model.eval()
            with torch.no_grad():
                cond = condition.to(device)
                if name == "sssd_ecg":
                    test_settings = {**settings, "diffusion_steps": 4}
                    output = ddpm_sample(models["model"], batch, test_settings, device)
                elif name == "cvae":
                    decoder = models["model"].decoder
                    output = decoder(torch.randn(batch, decoder.latent_dim, device=device), cond)
                else:
                    output = gan_output(name, models["generator"], cond, settings["length"])
                if output.shape != (batch, 1, 2500) or not torch.isfinite(output).all():
                    raise RuntimeError(f"Invalid output from {name}")
            report = {"model": LABELS[name], "profile": args.profile, "device": str(device),
                      "parameters": parameter_counts(models), "micro_batch": batch,
                      "seconds_per_test_update": sum(times) / len(times),
                      "update_definition": "one D and one G update" if name in ("wgan_gp", "pulse2pulse")
                                           else "one model update",
                      "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
                                                 if device.type == "cuda" else None,
                      "passed": True}
            if name == "sssd_ecg":
                report["sampling_steps_in_smoke_only"] = 4
                report["formal_sampling_steps"] = settings["diffusion_steps"]
            del models, optimizers, gradients, output
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report["elapsed_seconds"] = time.perf_counter() - started
        reports.append(report)
        print(json.dumps(report), flush=True)
    path = args.output_root.resolve() / f"{args.action}_{args.profile}_{device.type}.json"
    write_json({"purpose": "implementation check on random signals; not a scientific comparison",
                "results": reports}, path)
    print(f"Report: {path}")


def main():
    args = parser().parse_args()
    if args.action == "doctor":
        doctor(args)
        return
    for name in ("num_samples", "sample_batch_size", "micro_batch", "accumulation", "epochs",
                 "steps_per_epoch", "critic_steps", "threads", "benchmark_updates", "benchmark_batch"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    try:
        import torch
    except ImportError as error:
        raise SystemExit("PyTorch is missing. Activate the server's original af_pinn environment.") from error
    from af_pinn_gen.lite_baselines.engine import configure_threads, generation, select_device, training
    settings = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))[args.profile]
    settings = copy.deepcopy(settings)
    names = NAMES if args.model == "all" else (args.model,)
    for name in names:
        if name == "ecgsyn":
            continue
        for argument, field in (("micro_batch", "micro_batch"), ("accumulation", "accumulation"),
                                ("epochs", "epochs"), ("steps_per_epoch", "steps_per_epoch")):
            if getattr(args, argument) is not None:
                settings[name][field] = getattr(args, argument)
        if args.critic_steps is not None and name in ("wgan_gp", "pulse2pulse"):
            settings[name]["critic_steps"] = args.critic_steps
    if args.threads is not None:
        settings["threads"] = args.threads
    configure_threads(settings)
    device = select_device(args.device)
    if args.action in ("smoke", "benchmark"):
        smoke_or_benchmark(args, settings, names, device)
        return
    # Run models/seeds sequentially so independent jobs do not compete for GPU memory.
    for seed in args.seeds:
        args.seed = seed
        for name in names:
            if args.action == "train":
                training(name, copy.deepcopy(settings), args.profile, args, device)
            else:
                generation(name, copy.deepcopy(settings), args.profile, args, device)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Use --resume to continue from the last completed epoch.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        if "out of memory" in str(error).lower():
            print("GPU out of memory. Close GPU applications, use --micro-batch 1, or start a new "
                  "experiment with --profile server_tiny / --device cpu.", file=sys.stderr)
        raise
