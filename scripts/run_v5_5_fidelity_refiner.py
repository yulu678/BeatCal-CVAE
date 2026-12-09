from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _complete(path: Path) -> bool:
    return (path / "training_complete.json").exists() and (path / "best.pt").exists()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the frozen-physiology V5.5 waveform fidelity refiner"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "paper_v5_5_fidelity_refiner.yaml",
    )
    parser.add_argument(
        "--v5-3-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_3_curriculum"
            / "rpeak_offset_full"
        ),
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "paper_v5_5_fidelity_refiner",
    )
    parser.add_argument("--stage", choices=("screen", "formal"), default="screen")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = args.seeds
    if seeds is None:
        seeds = [42] if args.stage == "screen" else [42, 123, 2026]
    if args.stage == "screen" and seeds != [42]:
        raise ValueError("The screening stage must use only seed 42")

    for seed in seeds:
        output = args.runs_root.resolve() / args.stage / f"seed_{seed}"
        if args.skip_completed and _complete(output):
            print(f"SKIP completed: {output}", flush=True)
            continue
        source = args.v5_3_root.resolve() / f"seed_{seed}" / "best.pt"
        if not source.exists() and not args.dry_run:
            raise FileNotFoundError(f"Missing same-seed V5.3 checkpoint: {source}")
        command = [
            sys.executable,
            "-u",
            "-m",
            "af_pinn_gen.train",
            "--config",
            str(args.config.resolve()),
            "--set",
            f"seed={seed}",
            "--set",
            f"experiment_name=v5_5_fidelity_refiner_{args.stage}",
            "--set",
            f"output_dir={output}",
            "--set",
            f"train.epochs={args.epochs}",
        ]
        latest = output / "latest.pt"
        if latest.exists() and not _complete(output):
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

