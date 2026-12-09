from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the seed-42 V5.5b condition-preserving refiner screen"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=(
            PROJECT_ROOT
            / "configs"
            / "paper_v5_5b_condition_preserving_refiner.yaml"
        ),
    )
    parser.add_argument(
        "--v5-3-checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_3_curriculum"
            / "rpeak_offset_full"
            / "seed_42"
            / "best.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_5b_condition_preserving_refiner"
            / "seed_42"
        ),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    source = args.v5_3_checkpoint.resolve()
    if not source.exists() and not args.dry_run:
        raise FileNotFoundError(f"Missing V5.3 seed-42 checkpoint: {source}")

    command = [
        sys.executable,
        "-u",
        "-m",
        "af_pinn_gen.train",
        "--config",
        str(args.config.resolve()),
        "--set",
        "seed=42",
        "--set",
        f"output_dir={output}",
        "--set",
        f"train.epochs={args.epochs}",
    ]
    latest = output / "latest.pt"
    complete = output / "training_complete.json"
    if latest.exists() and not complete.exists():
        command.extend(["--resume", str(latest)])
    else:
        command.extend(["--init-from", str(source)])
    if args.device:
        command.extend(["--device", args.device])
    print(" ".join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
