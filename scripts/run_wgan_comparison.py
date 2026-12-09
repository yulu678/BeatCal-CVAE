from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _completed(directory: Path, epochs: int) -> bool:
    complete = directory / "training_complete.json"
    if complete.exists():
        return True
    metrics = directory / "metrics.csv"
    checkpoint = directory / "best.pt"
    if not metrics.exists() or not checkpoint.exists():
        return False
    with metrics.open("r", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in handle) - 1) >= epochs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the three-seed conditional WGAN-GP comparison")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "comparison_wgan_gp.yaml",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "comparison_baselines" / "wgan_gp",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for seed in args.seeds:
        output = args.runs_root.resolve() / f"seed_{seed}"
        if args.skip_completed and _completed(output, args.epochs):
            print(f"SKIP completed: {output}")
            continue
        command = [
            sys.executable,
            "-u",
            "-m",
            "af_pinn_gen.train_wgan_gp",
            "--config",
            str(args.config.resolve()),
            "--set",
            f"seed={seed}",
            "--set",
            f"output_dir={output}",
            "--set",
            f"train.epochs={args.epochs}",
        ]
        latest = output / "latest.pt"
        if latest.exists() and not _completed(output, args.epochs):
            command.extend(["--resume", str(latest)])
        if args.device:
            command.extend(["--device", args.device])
        print(" ".join(map(str, command)), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
