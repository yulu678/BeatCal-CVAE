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
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINES = ("ecgsyn", "wgan_gp")


def _run(command: list[str], dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _read(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _flatten(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten(f"{prefix}/{key}" if prefix else key, child, output)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        output[prefix] = value


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["baseline", "seed"] + sorted(
        {key for row in rows for key in row if key not in {"baseline", "seed"}}
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_aggregate(path: Path, rows: list[dict[str, Any]]) -> None:
    records: list[dict[str, Any]] = []
    metrics = sorted(
        {key for row in rows for key in row if key not in {"baseline", "seed"}}
    )
    for baseline in sorted({str(row["baseline"]) for row in rows}):
        selected = [row for row in rows if row["baseline"] == baseline]
        for metric in metrics:
            values = np.asarray(
                [row[metric] for row in selected if metric in row], dtype=float
            )
            values = values[np.isfinite(values)]
            if not values.size:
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
                    "baseline": baseline,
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
            fieldnames=["baseline", "metric", "n", "mean", "std", "ci95_low", "ci95_high"],
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate, evaluate and aggregate matched ECGSYN and WGAN-GP baselines"
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "comparison_baselines",
    )
    parser.add_argument(
        "--condition-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_3_curriculum"
            / "rpeak_offset_full"
        ),
    )
    parser.add_argument("--baselines", nargs="+", choices=BASELINES, default=list(BASELINES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--afdb-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "afdb")
    parser.add_argument("--ltafdb-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "ltafdb")
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for baseline in args.baselines:
        for seed in args.seeds:
            condition_csv = (
                args.condition_root.resolve()
                / f"seed_{seed}"
                / "afdb_matched_conditions.csv"
            )
            if not condition_csv.exists() and not args.dry_run:
                raise FileNotFoundError(f"Missing matched conditions: {condition_csv}")
            run_dir = args.runs_root.resolve() / baseline / f"seed_{seed}"
            generated = run_dir / "generated_afdb_matched.npz"
            quality = run_dir / "afdb_quality.json"
            rhythm_dir = run_dir / "rhythm_coverage"
            rhythm = rhythm_dir / "rhythm_coverage.json"
            run_dir.mkdir(parents=True, exist_ok=True)
            if not (args.skip_existing and generated.exists()):
                if baseline == "ecgsyn":
                    command = [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "generate_ecgsyn.py"),
                        "--conditions",
                        str(condition_csv),
                        "--output",
                        str(generated),
                        "--seed",
                        str(seed),
                    ]
                else:
                    checkpoint = run_dir / "best.pt"
                    if not checkpoint.exists() and not args.dry_run:
                        raise FileNotFoundError(f"Missing WGAN-GP checkpoint: {checkpoint}")
                    command = [
                        sys.executable,
                        "-m",
                        "af_pinn_gen.generate_wgan_gp",
                        "--checkpoint",
                        str(checkpoint),
                        "--conditions",
                        str(condition_csv),
                        "--output",
                        str(generated),
                        "--seed",
                        str(seed),
                    ]
                    if args.device:
                        command.extend(["--device", args.device])
                _run(command, args.dry_run)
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
                        str(args.maximum),
                        "--seed",
                        str(seed),
                        "--output",
                        str(quality),
                    ],
                    args.dry_run,
                )
            else:
                print(f"SKIP existing: {quality}")

            if not (args.skip_existing and rhythm.exists()):
                _run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "analyze_rhythm_coverage.py"),
                        "--generated",
                        str(generated),
                        "--real-root",
                        str(args.afdb_root.resolve()),
                        "--real-split",
                        "external",
                        "--output-dir",
                        str(rhythm_dir),
                        "--maximum",
                        str(args.maximum),
                        "--seed",
                        str(seed),
                    ],
                    args.dry_run,
                )
            else:
                print(f"SKIP existing: {rhythm}")

            if not args.dry_run:
                row: dict[str, Any] = {"baseline": baseline, "seed": seed}
                _flatten("quality", _read(quality), row)
                _flatten("rhythm", _read(rhythm), row)
                rows.append(row)

    if rows:
        args.runs_root.mkdir(parents=True, exist_ok=True)
        _write_rows(args.runs_root / "summary_per_seed.csv", rows)
        _write_aggregate(args.runs_root / "summary_mean_ci95.csv", rows)
        print(f"comparison summaries written under {args.runs_root.resolve()}")


if __name__ == "__main__":
    main()
