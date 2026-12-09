from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Every experiment uses the same dataset, optimizer, epoch budget and model
# width. Only the mechanism named by the ablation is changed.
ABLATIONS = {
    "plain_cvae": [
        "model.output_mode=free",
        "model.rhythm_mode=independent",
        "loss.mrstft=0",
        "loss.phase_ode=0",
        "loss.fwave_ode=0",
        "loss.rhythm_condition=0",
        "loss.fwave_condition=0",
        "loss.fwave_supervision=0",
        "loss.baseline_smooth=0",
    ],
    "no_pinn": [
        "model.output_mode=free",
        "model.rhythm_mode=independent",
        "loss.phase_ode=0",
        "loss.fwave_ode=0",
        "loss.rhythm_condition=0",
        "loss.fwave_condition=0",
        "loss.fwave_supervision=0",
        "loss.baseline_smooth=0",
    ],
    "no_rr_calibration": [
        "model.rhythm_mode=integrated",
    ],
    "no_fwave": [
        "model.num_fwave=0",
        "loss.fwave_ode=0",
        "loss.fwave_condition=0",
        "loss.fwave_supervision=0",
    ],
    "full": [],
}


def _completed(output: Path, epochs: int | None) -> bool:
    if (output / "training_complete.json").exists():
        return True
    metrics = output / "metrics.csv"
    checkpoint = output / "best.pt"
    if not metrics.exists() or not checkpoint.exists():
        return False
    if epochs is None:
        return True
    with metrics.open("r", encoding="utf-8") as handle:
        completed_epochs = max(0, sum(1 for _ in handle) - 1)
    return completed_epochs >= epochs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run fair V4 publication ablations")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "paper_ablation.yaml",
    )
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs" / "paper_ablations")
    parser.add_argument("--experiments", nargs="+", choices=list(ABLATIONS), default=list(ABLATIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=None, help="Override the shared epoch budget")
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    for experiment in args.experiments:
        for seed in args.seeds:
            output = args.runs_root.resolve() / experiment / f"seed_{seed}"
            if args.skip_completed and _completed(output, args.epochs):
                print(f"SKIP completed: {output}")
                continue
            command = [
                sys.executable,
                "-u",
                "-m",
                "af_pinn_gen.train",
                "--config",
                str(args.config.resolve()),
                "--set",
                f"experiment_name={experiment}",
                "--set",
                f"seed={seed}",
                "--set",
                f"output_dir={output}",
            ]
            if args.epochs is not None:
                command.extend(["--set", f"train.epochs={args.epochs}"])
            latest = output / "latest.pt"
            if latest.exists() and not _completed(output, args.epochs):
                command.extend(["--resume", str(latest)])
            if args.device:
                command.extend(["--device", args.device])
            for override in ABLATIONS[experiment]:
                command.extend(["--set", override])
            print(" ".join(map(str, command)), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
