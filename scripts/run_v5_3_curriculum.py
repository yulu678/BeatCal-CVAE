from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "rpeak_offset_no_dynamic_loss": [
        "loss.rhythm_rmssd=0",
        "loss.rhythm_pnn50=0",
        "loss.rhythm_lag1=0",
        "loss.rhythm_delta_std=0",
    ],
    "rpeak_offset_full": [],
}


def _complete(path: Path) -> bool:
    return (path / "training_complete.json").exists() and (path / "best.pt").exists()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune formal V5.3 runs from same-seed pretrained V4 checkpoints"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "paper_v5_3_curriculum.yaml",
    )
    parser.add_argument(
        "--v4-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "paper_ablations" / "full",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "paper_v5_3_curriculum",
    )
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for experiment in args.experiments:
        for seed in args.seeds:
            output = args.runs_root.resolve() / experiment / f"seed_{seed}"
            if args.skip_completed and _complete(output):
                print(f"SKIP completed: {output}", flush=True)
                continue
            init_checkpoint = args.v4_root.resolve() / f"seed_{seed}" / "best.pt"
            if not init_checkpoint.exists() and not args.dry_run:
                raise FileNotFoundError(f"Missing same-seed V4 checkpoint: {init_checkpoint}")
            command = [
                sys.executable, "-u", "-m", "af_pinn_gen.train",
                "--config", str(args.config.resolve()),
                "--set", f"experiment_name={experiment}",
                "--set", f"seed={seed}",
                "--set", f"output_dir={output}",
                "--set", f"train.epochs={args.epochs}",
            ]
            latest = output / "latest.pt"
            if latest.exists() and not _complete(output):
                command.extend(["--resume", str(latest)])
            else:
                command.extend(["--init-from", str(init_checkpoint)])
            if args.device:
                command.extend(["--device", args.device])
            for override in EXPERIMENTS[experiment]:
                command.extend(["--set", override])
            print(" ".join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
