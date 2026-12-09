"""Paired final-architecture ablation. Dry-run uses only the standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"full": True, "no_rr_hard_calibration": False}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--device", default="cuda")
    p.add_argument("--stages", nargs="+", choices=["train", "evaluate"], default=["train", "evaluate"])
    p.add_argument("--config", type=Path, default=ROOT / "configs/beatcal_rr_calibration_ablation.yaml")
    p.add_argument("--init-root", type=Path, default=ROOT / "runs/paper_ablations/full")
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs/beatcal_rr_calibration_ablation_20261102")
    p.add_argument("--num-samples", type=int, default=2000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-completed", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    target_hashes = {}
    if args.epochs < 1 or args.num_samples < 1:
        p.error("epochs and num-samples must be positive")
    if not args.dry_run and args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES explicitly after server GPU preflight")
    if not args.dry_run and "train" in args.stages:
        # Both arms use the same current target schema, not historical cached metrics.
        import numpy as np
        import yaml
        from af_pinn_gen.data.signal_features import RHYTHM_TARGET_NAMES, RHYTHM_TARGET_FILENAME
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        data_root = Path(config["data"]["root"])
        data_root = data_root if data_root.is_absolute() else ROOT / data_root
        for split in ("train", "val"):
            path = data_root / split / RHYTHM_TARGET_FILENAME
            if not path.is_file():
                raise FileNotFoundError(f"Missing current adjacency-preserving targets: {path}; prepare targets first")
            target = np.load(path, mmap_mode="r")
            if target.ndim != 2 or target.shape[1] != len(RHYTHM_TARGET_NAMES):
                raise ValueError(f"Target schema mismatch: {path}")
            target_hashes[str(path.resolve())] = digest(path)
        for seed in args.seeds:
            if not (args.init_root / f"seed_{seed}/best.pt").is_file():
                raise FileNotFoundError(args.init_root / f"seed_{seed}/best.pt")
    for variant in args.variants:
        for seed in args.seeds:
            run = args.runs_root.resolve() / variant / f"seed_{seed}"
            init = args.init_root.resolve() / f"seed_{seed}/best.pt"
            completed = (run / "training_complete.json").exists() and (run / "best.pt").exists()
            if "train" not in args.stages:
                continue
            command = [sys.executable, "-u", "-m", "af_pinn_gen.train", "--config", str(args.config.resolve()),
                       "--set", f"seed={seed}", "--set", f"experiment_name={variant}",
                       "--set", f"output_dir={run}", "--set", f"train.epochs={args.epochs}",
                       "--set", f"model.rr_hard_calibration={str(VARIANTS[variant]).lower()}",
                       "--device", args.device]
            latest = run / "latest.pt"
            manifest_path = run / "ablation_manifest.json"
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
            if not args.dry_run:
                manifest = {"variant": variant, "seed": seed, "rr_hard_calibration": VARIANTS[variant],
                            "epochs": args.epochs, "config_sha256": digest(args.config),
                            "initial_checkpoint": str(init), "initial_checkpoint_sha256": digest(init),
                            "target_sha256": target_hashes,
                            "source_sha256": {name: digest(ROOT / name) for name in (
                                "src/af_pinn_gen/models/generator.py", "src/af_pinn_gen/models/cvae_pinn.py",
                                "src/af_pinn_gen/models/encoder.py", "src/af_pinn_gen/train.py",
                                "src/af_pinn_gen/losses.py", "src/af_pinn_gen/data/signal_features.py")}}
                if completed and args.skip_completed:
                    if old_manifest != manifest:
                        raise RuntimeError(f"Completed run uses a different manifest: {run}")
                    print(f"SKIP verified completed: {run}", flush=True)
                    continue
                if run.exists() and any(run.iterdir()):
                    if not args.resume or not latest.exists() or old_manifest != manifest:
                        raise RuntimeError(f"Refusing overwrite or mismatched resume: {run}")
                run.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            if args.resume and latest.exists():
                command += ["--resume", str(latest)]
            else:
                command += ["--init-from", str(init)]
            print(subprocess.list2cmdline(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, check=True)
    if "evaluate" in args.stages:
        command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_v5_3.py"),
                   "--runs-root", str(args.runs_root.resolve()), "--experiments", *args.variants,
                   "--seeds", *map(str, args.seeds), "--num-samples", str(args.num_samples),
                   "--device", args.device]
        if args.dry_run:
            command += ["--dry-run"]
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            # Recompute outputs with current code; do not reuse historical evaluation caches.
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
