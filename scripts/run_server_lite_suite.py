"""Train, generate and evaluate five Lite baselines in the existing server project."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("ecgsyn", "cvae", "wgan_gp", "pulse2pulse", "sssd_ecg")
STAGES = ("train", "generate", "evaluate", "rhythm", "tstr")
LITE_ENTRY = PROJECT_ROOT / "scripts/run_lightweight_comparisons.py"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--models", nargs="+", choices=(*MODEL_NAMES, "all"), default=["all"])
    result.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    result.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES[:-1]))
    result.add_argument("--profile", choices=("server_lite", "server_tiny"), default="server_lite")
    result.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    result.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "runs/server_lite_baselines")
    result.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/ltafdb")
    result.add_argument("--afdb-root", type=Path, default=PROJECT_ROOT / "data/processed/afdb")
    result.add_argument("--cinc-root", type=Path, default=PROJECT_ROOT / "data/processed/cinc2017")
    result.add_argument("--protocol", choices=("matched", "train-prior"), default="matched")
    result.add_argument("--num-samples", type=int, default=2000)
    result.add_argument("--sample-batch-size", type=int, default=4)
    result.add_argument("--epochs", type=int)
    result.add_argument("--steps-per-epoch", type=int)
    result.add_argument("--micro-batch", type=int)
    result.add_argument("--accumulation", type=int)
    result.add_argument("--classifier-seeds", nargs="+", type=int, default=[42, 123, 2026])
    result.add_argument("--resume", action="store_true")
    result.add_argument("--skip-existing", action="store_true")
    result.add_argument("--overwrite-generated", action="store_true",
                        help="Explicitly replace existing Lite-generated archives; checkpoints are never replaced by this flag")
    result.add_argument("--dry-run", action="store_true")
    return result


def selected_models(values):
    if "all" in values:
        if len(values) != 1:
            raise ValueError("Use --models all, or list individual model names")
        return MODEL_NAMES
    return tuple(dict.fromkeys(values))


def run(command, dry_run):
    print(shlex.join([str(value) for value in command]), flush=True)
    if not dry_run:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(PROJECT_ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
        subprocess.run([str(value) for value in command], cwd=PROJECT_ROOT, env=environment, check=True)


def desired_settings(args, name):
    settings = json.loads((PROJECT_ROOT / "configs/server_lite_baselines.json").read_text())[args.profile]
    if name != "ecgsyn":
        for argument in ("epochs", "steps_per_epoch", "micro_batch", "accumulation"):
            value = getattr(args, argument)
            if value is not None:
                settings[name][argument] = value
    return settings


def completed_training(directory, args, name, seed):
    try:
        marker = json.loads((directory / "training_complete.json").read_text())
        config = json.loads((directory / "effective_config.json").read_text())
        return (marker["model"] == name and marker["profile"] == args.profile
                and marker["seed"] == seed and config["seed"] == seed
                and config["profile"] == args.profile and config["settings"] == desired_settings(args, name)
                and Path(config["data_root"]).resolve() == args.data_root.resolve()
                and marker["target_epochs"] == config["settings"][name]["epochs"]
                and (directory / "training_complete.json").stat().st_mtime >= (directory / "latest.pt").stat().st_mtime
                and (directory / marker["generation_checkpoint"]).exists())
    except (OSError, ValueError, KeyError):
        return False


def ready_archive(path, args, name, seed):
    if not path.exists():
        return False
    import numpy as np
    try:
        if name != "ecgsyn":
            checkpoint = path.parent / ("latest.pt" if name == "sssd_ecg" else "best.pt")
            if not checkpoint.exists() or path.stat().st_mtime < checkpoint.stat().st_mtime:
                return False
        with np.load(path, allow_pickle=False) as archive:
            expected_protocol = args.protocol if name in ("ecgsyn", "cvae", "wgan_gp") else "unconditional_af"
            return (archive["signals"].shape == (args.num_samples, 2500)
                    and int(archive["seed"]) == seed and str(archive["profile"]) == args.profile
                    and str(archive["conditioning"]) == expected_protocol)
    except (OSError, ValueError, KeyError):
        return False


def ready_report(path, generated, number):
    try:
        value = json.loads(path.read_text())
        return value.get("num_generated") == number and path.stat().st_mtime >= generated.stat().st_mtime
    except (OSError, ValueError):
        return False


def flatten(prefix, value, result):
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}/{key}" if prefix else key, item, result)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        result[prefix] = value


def summarize(root, models, seeds):
    rows = []
    for name in models:
        for seed in seeds:
            directory = root / name / f"seed_{seed}"
            row = {"model": name if name == "ecgsyn" else name + "_lite", "seed": seed}
            for prefix, path in (("quality", directory / "afdb_quality.json"),
                                 ("rhythm", directory / "rhythm_coverage/rhythm_coverage.json")):
                if path.exists():
                    flatten(prefix, json.loads(path.read_text()), row)
            if len(row) > 2:
                rows.append(row)
    if not rows:
        return
    columns = ["model", "seed"] + sorted(set().union(*(row.keys() for row in rows)) - {"model", "seed"})
    with (root / "summary_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = []
    for name in sorted({row["model"] for row in rows}):
        for metric in columns[2:]:
            values = [row[metric] for row in rows if row["model"] == name and metric in row]
            if values:
                aggregate.append({"model": name, "metric": metric, "n": len(values),
                                  "mean": statistics.mean(values),
                                  "std_sample": statistics.stdev(values) if len(values) > 1 else ""})
    with (root / "summary_mean_std.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "metric", "n", "mean", "std_sample"])
        writer.writeheader()
        writer.writerows(aggregate)


def main():
    args = parser().parse_args()
    for key in ("num_samples", "sample_batch_size", "epochs", "steps_per_epoch", "micro_batch", "accumulation"):
        value = getattr(args, key)
        if value is not None and value < 1:
            raise ValueError(f"{key} must be positive")
    models = selected_models(args.models)
    root = args.output_root.resolve()
    evaluation_root = root if args.protocol == "matched" else root / "train_prior_evaluation"
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
    archive_name = "generated_afdb_matched.npz" if args.protocol == "matched" else "generated_train_prior.npz"
    for seed in args.seeds:
        for name in models:
            directory = root / name / f"seed_{seed}"
            evaluation_directory = evaluation_root / name / f"seed_{seed}"
            generated = directory / archive_name
            base = [sys.executable, "-u", str(LITE_ENTRY)]
            common = ["--model", name, "--seeds", str(seed), "--profile", args.profile,
                      "--device", args.device, "--data-root", str(args.data_root.resolve()),
                      "--output-root", str(root)]
            if "train" in args.stages and name != "ecgsyn":
                if args.skip_existing and completed_training(directory, args, name, seed):
                    print(f"SKIP completed Lite training: {name}, seed {seed}", flush=True)
                else:
                    command = base + ["train"] + common
                    for key in ("epochs", "steps_per_epoch", "micro_batch", "accumulation"):
                        value = getattr(args, key)
                        if value is not None:
                            command += ["--" + key.replace("_", "-"), str(value)]
                    if args.resume and (directory / "latest.pt").exists():
                        command.append("--resume")
                    run(command, args.dry_run)
            if "generate" in args.stages:
                if args.skip_existing and not args.overwrite_generated and ready_archive(generated, args, name, seed):
                    print(f"SKIP existing generated archive: {generated}", flush=True)
                else:
                    command = base + ["generate"] + common + ["--protocol", args.protocol,
                        "--num-samples", str(args.num_samples), "--sample-batch-size", str(args.sample_batch_size)]
                    if args.protocol == "matched":
                        command += ["--condition-root", str(args.afdb_root.resolve())]
                    if args.overwrite_generated:
                        command.append("--overwrite-generated")
                    if generated.exists() and not args.overwrite_generated and not args.dry_run:
                        raise FileExistsError(f"An existing archive was not eligible for skipping: {generated}. "
                                              "Choose a new output root or explicitly use --overwrite-generated.")
                    run(command, args.dry_run)
            if not args.dry_run and any(stage in args.stages for stage in ("evaluate", "rhythm", "tstr")):
                if not ready_archive(generated, args, name, seed):
                    raise FileNotFoundError(f"Missing or mismatched Lite archive: {generated}. Run --stages generate first.")
            if "evaluate" in args.stages:
                report = evaluation_directory / "afdb_quality.json"
                if not (args.skip_existing and ready_report(report, generated, args.num_samples)):
                    run([sys.executable, "-u", "-m", "af_pinn_gen.evaluate", "--generated", str(generated),
                         "--real-root", str(args.afdb_root.resolve()), "--split", "external",
                         "--train-root", str(args.data_root.resolve()), "--train-split", "train",
                         "--maximum", str(args.num_samples), "--seed", str(seed), "--output", str(report)], args.dry_run)
            if "rhythm" in args.stages:
                output = evaluation_directory / "rhythm_coverage"
                report = output / "rhythm_coverage.json"
                if not (args.skip_existing and ready_report(report, generated, args.num_samples)):
                    run([sys.executable, "-u", str(PROJECT_ROOT / "scripts/analyze_rhythm_coverage.py"),
                         "--generated", str(generated), "--real-root", str(args.afdb_root.resolve()),
                         "--real-split", "external", "--maximum", str(args.num_samples),
                         "--seed", str(seed), "--output-dir", str(output)], args.dry_run)
            if "tstr" in args.stages:
                command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/run_tstr_multiseed.py"),
                     "--generated", str(generated), "--cinc-root", str(args.cinc_root.resolve()),
                     "--output-dir", str(evaluation_directory / "tstr"),
                     "--seeds", *map(str, args.classifier_seeds)]
                if args.device != "auto":
                    command += ["--device", args.device]
                run(command, args.dry_run)
    if not args.dry_run:
        if evaluation_root.exists():
            summarize(evaluation_root, models, args.seeds)
        print(f"Lite outputs and summaries: {root}", flush=True)


if __name__ == "__main__":
    main()
