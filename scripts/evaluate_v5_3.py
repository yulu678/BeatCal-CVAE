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
DEFAULT_EXPERIMENTS = ["rpeak_offset_no_dynamic_loss", "rpeak_offset_full"]


def _run(command: list[str], dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _flatten(prefix: str, value: Any, row: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten(f"{prefix}/{key}" if prefix else key, child, row)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        row[prefix] = value


def _read(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["experiment", "seed"] + sorted(
        {key for row in rows for key in row if key not in {"experiment", "seed"}}
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_aggregate(path: Path, rows: list[dict[str, Any]]) -> None:
    records: list[dict[str, Any]] = []
    metrics = sorted({key for row in rows for key in row if key not in {"experiment", "seed"}})
    for experiment in sorted({str(row["experiment"]) for row in rows}):
        selected = [row for row in rows if row["experiment"] == experiment]
        for metric in metrics:
            values = np.asarray([row[metric] for row in selected if metric in row], dtype=float)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if values.size > 1 else 0.0
            half_width = (
                float(stats.t.ppf(0.975, values.size - 1) * std / math.sqrt(values.size))
                if values.size > 1 else 0.0
            )
            records.append({
                "experiment": experiment,
                "metric": metric,
                "n": int(values.size),
                "mean": mean,
                "std": std,
                "ci95_low": mean - half_width,
                "ci95_high": mean + half_width,
            })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["experiment", "metric", "n", "mean", "std", "ci95_low", "ci95_high"],
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and aggregate formal V5.3 runs")
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs" / "paper_v5_3")
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--afdb-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "afdb")
    parser.add_argument("--ltafdb-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "ltafdb")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--skip-quality-evaluation",
        action="store_true",
        help=(
            "Do not invoke evaluate_ablation.py; only build rhythm realization "
            "and coverage summaries from existing generated archives."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base_command = [
        sys.executable, "-u", str(PROJECT_ROOT / "scripts" / "evaluate_ablation.py"),
        "--runs-root", str(args.runs_root.resolve()),
        "--experiments", *args.experiments,
        "--seeds", *map(str, args.seeds),
        "--afdb-root", str(args.afdb_root.resolve()),
        "--ltafdb-root", str(args.ltafdb_root.resolve()),
        "--num-samples", str(args.num_samples),
    ]
    if args.device:
        base_command.extend(["--device", args.device])
    if args.skip_existing:
        base_command.append("--skip-existing")
    if args.dry_run:
        base_command.append("--dry-run")
    if not args.skip_quality_evaluation:
        _run(base_command, False)

    rows: list[dict[str, Any]] = []
    for experiment in args.experiments:
        for seed in args.seeds:
            run_dir = args.runs_root.resolve() / experiment / f"seed_{seed}"
            generated = run_dir / "generated_afdb_matched.npz"
            rhythm_dir = run_dir / "rhythm_coverage"
            rhythm_json = rhythm_dir / "rhythm_coverage.json"
            realization_json = run_dir / "rhythm_realization.json"
            if not generated.exists() and not args.dry_run:
                raise FileNotFoundError(f"Missing generated archive: {generated}")
            if not (args.skip_existing and realization_json.exists()):
                _run([
                    sys.executable, str(PROJECT_ROOT / "scripts" / "diagnose_rhythm_realization.py"),
                    "--generated", str(generated),
                    "--maximum", str(args.num_samples),
                    "--output", str(realization_json),
                ], args.dry_run)
            if not (args.skip_existing and rhythm_json.exists()):
                _run([
                    sys.executable, str(PROJECT_ROOT / "scripts" / "analyze_rhythm_coverage.py"),
                    "--generated", str(generated),
                    "--real-root", str(args.afdb_root.resolve()),
                    "--real-split", "external",
                    "--output-dir", str(rhythm_dir),
                    "--maximum", str(args.num_samples),
                    "--seed", str(seed),
                ], args.dry_run)
            if not args.dry_run:
                row: dict[str, Any] = {"experiment": experiment, "seed": seed}
                _flatten("rhythm", _read(rhythm_json), row)
                _flatten("realization", _read(realization_json), row)
                rows.append(row)

    if rows:
        args.runs_root.mkdir(parents=True, exist_ok=True)
        _write_csv(args.runs_root / "rhythm_summary_per_seed.csv", rows)
        _write_aggregate(args.runs_root / "rhythm_summary_mean_ci95.csv", rows)
        print(f"V5.3 rhythm summaries written under {args.runs_root.resolve()}")


if __name__ == "__main__":
    main()
