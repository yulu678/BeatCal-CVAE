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


def _aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = sorted({str(item["mode"]) for item in results})
    metrics = ["accuracy", "macro_f1", "auroc", "sensitivity", "specificity"]
    for mode in modes:
        selected = [item for item in results if item["mode"] == mode]
        for metric in metrics:
            values = np.asarray([float(item[metric]) for item in selected], dtype=float)
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if values.size > 1 else 0.0
            half_width = (
                float(stats.t.ppf(0.975, values.size - 1) * std / math.sqrt(values.size))
                if values.size > 1
                else 0.0
            )
            rows.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "n": int(values.size),
                    "mean": mean,
                    "std": std,
                    "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width,
                }
            )
    return rows


def _paired_deltas(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    comparisons = {
        "augmented_minus_real": ("augmented", "real"),
        "oversampled_minus_real": ("real_oversampled", "real"),
        "augmented_minus_oversampled": ("augmented", "real_oversampled"),
        "low_augmented_minus_low_real": ("low_real_augmented", "low_real"),
        "low_oversampled_minus_low_real": ("low_real_oversampled", "low_real"),
        "low_augmented_minus_low_oversampled": (
            "low_real_augmented",
            "low_real_oversampled",
        ),
    }
    by_key = {(int(item["seed"]), str(item["mode"])): item for item in results}
    rows: list[dict[str, Any]] = []
    metrics = ["macro_f1", "auroc", "sensitivity", "specificity"]
    seeds = sorted({int(item["seed"]) for item in results})
    for label, (treatment, control) in comparisons.items():
        for metric in metrics:
            values = np.asarray(
                [
                    float(by_key[(seed, treatment)][metric])
                    - float(by_key[(seed, control)][metric])
                    for seed in seeds
                    if (seed, treatment) in by_key and (seed, control) in by_key
                ],
                dtype=float,
            )
            if values.size == 0:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if values.size > 1 else 0.0
            half_width = (
                float(stats.t.ppf(0.975, values.size - 1) * std / math.sqrt(values.size))
                if values.size > 1
                else 0.0
            )
            rows.append(
                {
                    "comparison": label,
                    "metric": metric,
                    "n": int(values.size),
                    "mean_delta": mean,
                    "std": std,
                    "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width,
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run paired multi-seed TSTR experiments")
    parser.add_argument("--cinc-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "cinc2017")
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "tstr_v4")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--low-real-fraction", type=float, default=0.10)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []
    for seed in args.seeds:
        output = args.output_dir / f"seed_{seed}.json"
        if args.skip_existing and output.exists():
            print(f"SKIP existing: {output}")
            with output.open("r", encoding="utf-8") as handle:
                all_results.extend(json.load(handle))
            continue
        command = [
            sys.executable,
            "-m",
            "af_pinn_gen.train_tstr",
            "--cinc-root",
            str(args.cinc_root.resolve()),
            "--generated",
            str(args.generated.resolve()),
            "--output",
            str(output.resolve()),
            "--mode",
            "all",
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--low-real-fraction",
            str(args.low_real_fraction),
            "--seed",
            str(seed),
        ]
        if args.device:
            command.extend(["--device", args.device])
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            with output.open("r", encoding="utf-8") as handle:
                all_results.extend(json.load(handle))

    if all_results:
        with (args.output_dir / "all_results.json").open("w", encoding="utf-8") as handle:
            json.dump(all_results, handle, indent=2)
        _write_csv(args.output_dir / "summary_mean_ci95.csv", _aggregate(all_results))
        _write_csv(args.output_dir / "paired_deltas.csv", _paired_deltas(all_results))
        print(f"TSTR summaries written to {args.output_dir}")


if __name__ == "__main__":
    main()
