from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

from af_pinn_gen.data.signal_features import CONDITION_NAMES, denormalize_conditions


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS = [
    "plain_cvae",
    "no_pinn",
    "no_rr_calibration",
    "no_fwave",
    "full",
]


def _run(command: list[str], dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _flatten_numeric(prefix: str, value: Any, row: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten_numeric(f"{prefix}/{key}" if prefix else key, child, row)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        row[prefix] = value


def _summary_row(
    experiment: str,
    seed: int,
    quality_path: Path,
    physics_path: Path | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {"experiment": experiment, "seed": seed}
    _flatten_numeric("quality", _read_json(quality_path), row)
    if physics_path and physics_path.exists():
        _flatten_numeric("physics", _read_json(physics_path), row)
    return row


def _write_matched_conditions(
    checkpoint_path: Path,
    afdb_root: Path,
    output_path: Path,
    requested: int,
    seed: int,
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ranges = checkpoint["config"]["data"]["condition_ranges"]
    available = np.load(afdb_root / "external" / "conditions.npy", mmap_mode="r")
    number = min(int(requested), len(available))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(available), number, replace=False)
    physical = denormalize_conditions(np.asarray(available[indices]), ranges)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(physical, columns=CONDITION_NAMES).to_csv(output_path, index=False)
    np.save(output_path.with_suffix(".indices.npy"), indices)
    return number


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["experiment", "seed"] + sorted(
        {key for row in rows for key in row if key not in {"experiment", "seed"}}
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_aggregate(path: Path, rows: list[dict[str, Any]]) -> None:
    records: list[dict[str, Any]] = []
    experiments = sorted({str(row["experiment"]) for row in rows})
    metrics = sorted(
        {key for row in rows for key in row if key not in {"experiment", "seed"}}
    )
    for experiment in experiments:
        selected = [row for row in rows if row["experiment"] == experiment]
        for metric in metrics:
            values = np.asarray(
                [float(row[metric]) for row in selected if metric in row], dtype=float
            )
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if values.size > 1 else 0.0
            half_width = (
                float(stats.t.ppf(0.975, values.size - 1) * std / math.sqrt(values.size))
                if values.size > 1
                else 0.0
            )
            records.append(
                {
                    "experiment": experiment,
                    "metric": metric,
                    "n": int(values.size),
                    "mean": mean,
                    "std": std,
                    "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width,
                }
            )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["experiment", "metric", "n", "mean", "std", "ci95_low", "ci95_high"],
        )
        writer.writeheader()
        writer.writerows(records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Condition-match, evaluate and aggregate all V4 ablations"
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "paper_ablations",
    )
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--afdb-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "afdb")
    parser.add_argument("--ltafdb-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "ltafdb")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse complete generated/quality/physics files when resuming evaluation",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows: list[dict[str, Any]] = []
    for experiment in args.experiments:
        for seed in args.seeds:
            run_dir = args.runs_root.resolve() / experiment / f"seed_{seed}"
            checkpoint = run_dir / "best.pt"
            condition_csv = run_dir / "afdb_matched_conditions.csv"
            generated = run_dir / "generated_afdb_matched.npz"
            quality = run_dir / "afdb_matched_quality.json"
            physics = run_dir / "afdb_physics.json"
            number = args.num_samples
            if not args.dry_run:
                if not checkpoint.exists():
                    raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
                if args.skip_existing and generated.exists():
                    with np.load(generated) as archive:
                        number = min(args.num_samples, len(archive["signals"]))
                else:
                    number = _write_matched_conditions(
                        checkpoint,
                        args.afdb_root.resolve(),
                        condition_csv,
                        args.num_samples,
                        seed,
                    )
            common_device = ["--device", args.device] if args.device else []
            if not (args.skip_existing and generated.exists()):
                _run(
                    [
                        sys.executable,
                        "-m",
                        "af_pinn_gen.generate",
                        "--checkpoint",
                        str(checkpoint),
                        "--conditions",
                        str(condition_csv),
                        "--output",
                        str(generated),
                        "--seed",
                        str(seed),
                        *common_device,
                    ],
                    args.dry_run,
                )
            else:
                print(f"SKIP existing: {generated}")
            if not (args.skip_existing and quality.exists()):
                _run(
                    [
                        sys.executable,
                        "-m",
                        "af_pinn_gen.evaluate",
                        "--generated",
                        str(generated),
                        "--real-root",
                        str(args.afdb_root.resolve()),
                        "--split",
                        "external",
                        "--train-root",
                        str(args.ltafdb_root.resolve()),
                        "--train-split",
                        "train",
                        "--privacy-real-root",
                        str(args.ltafdb_root.resolve()),
                        "--privacy-real-split",
                        "test",
                        "--maximum",
                        str(number),
                        "--output",
                        str(quality),
                        "--seed",
                        str(seed),
                    ],
                    args.dry_run,
                )
            else:
                print(f"SKIP existing: {quality}")
            physics_path: Path | None = None
            if experiment != "plain_cvae":
                physics_path = physics
                if not (args.skip_existing and physics.exists()):
                    _run(
                        [
                            sys.executable,
                            "-m",
                            "af_pinn_gen.evaluate_physics",
                            "--checkpoint",
                            str(checkpoint),
                            "--conditions",
                            str(args.afdb_root.resolve() / "external" / "conditions.npy"),
                            "--maximum",
                            str(number),
                            "--output",
                            str(physics),
                            "--seed",
                            str(seed),
                            *common_device,
                        ],
                        args.dry_run,
                    )
                else:
                    print(f"SKIP existing: {physics}")
            if not args.dry_run:
                rows.append(_summary_row(experiment, seed, quality, physics_path))

    if rows:
        args.runs_root.mkdir(parents=True, exist_ok=True)
        raw_path = args.runs_root / "summary_per_seed.csv"
        aggregate_path = args.runs_root / "summary_mean_ci95.csv"
        _write_rows(raw_path, rows)
        _write_aggregate(aggregate_path, rows)
        print(f"per-seed summary written to {raw_path}")
        print(f"aggregate summary written to {aggregate_path}")


if __name__ == "__main__":
    main()
