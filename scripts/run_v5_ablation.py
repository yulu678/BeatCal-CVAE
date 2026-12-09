from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "beatwise_no_dynamic_loss": [
        "loss.rhythm_rmssd=0",
        "loss.rhythm_pnn50=0",
        "loss.rhythm_lag1=0",
        "loss.rhythm_delta_std=0",
    ],
    "beatwise_full": [],
}


def completed(path: Path) -> bool:
    return (path / "training_complete.json").exists() and (path / "best.pt").exists()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the formal three-seed V5 rhythm ablation")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "paper_v5.yaml")
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs" / "paper_v5")
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    for experiment in args.experiments:
        for seed in args.seeds:
            output = args.runs_root.resolve() / experiment / f"seed_{seed}"
            if args.skip_completed and completed(output):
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
                "--set",
                f"train.epochs={args.epochs}",
            ]
            latest = output / "latest.pt"
            if latest.exists() and not completed(output):
                command.extend(["--resume", str(latest)])
            if args.device:
                command.extend(["--device", args.device])
            for override in EXPERIMENTS[experiment]:
                command.extend(["--set", override])
            print(" ".join(map(str, command)), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
