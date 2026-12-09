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
MODELS = ("ecgsyn", "pulse2pulse", "sssd_ecg", "ours")
STAGES = ("train", "generate", "evaluate", "rhythm", "tstr")
CONFIGS = {
    "pulse2pulse": PROJECT_ROOT / "configs" / "external_pulse2pulse.yaml",
    "sssd_ecg": PROJECT_ROOT / "configs" / "external_sssd_ecg.yaml",
}
MODULES = {
    "pulse2pulse": "af_pinn_gen.external_baselines.pulse2pulse",
    "sssd_ecg": "af_pinn_gen.external_baselines.sssd_ecg",
}


def _run(command: list[str], dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _ours_archive(seed: int) -> Path:
    return (
        PROJECT_ROOT
        / "runs"
        / "paper_v5_3_curriculum"
        / "rpeak_offset_full"
        / f"seed_{seed}"
        / "generated_afdb_matched.npz"
    )


def _external_run(root: Path, model: str, seed: int) -> Path:
    return root / model / f"seed_{seed}"


def _generated_archive(root: Path, model: str, seed: int) -> Path:
    if model == "ours":
        return _ours_archive(seed)
    return _external_run(root, model, seed) / "generated_afdb_matched.npz"


def _model_command(
    model: str,
    action: str,
    run_dir: Path,
    seed: int,
    device: str | None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        MODULES[model],
        action,
        "--config",
        str(CONFIGS[model]),
        "--set",
        f"seed={seed}",
        "--set",
        f"output_dir={run_dir}",
    ]
    if device:
        command.extend(["--device", device])
    return command


def _flatten(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten(f"{prefix}/{key}" if prefix else key, child, output)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        output[prefix] = value


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = ["model", "seed"] + sorted(
        {key for row in rows for key in row if key not in {"model", "seed"}}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    metrics = sorted({key for row in rows for key in row if key not in {"model", "seed"}})
    for model in MODELS:
        selected = [row for row in rows if row["model"] == model]
        for metric in metrics:
            values = np.asarray(
                [float(row[metric]) for row in selected if metric in row], dtype=float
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
            output.append(
                {
                    "model": model,
                    "metric": metric,
                    "n": int(values.size),
                    "mean": mean,
                    "std": std,
                    "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width,
                }
            )
    return output


def _write_aggregate(path: Path, rows: list[dict[str, Any]]) -> None:
    aggregate = _aggregate(rows)
    if not aggregate:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the paper comparison: ECGSYN, official Pulse2Pulse, official "
            "SSSD-ECG and CVAE-PINN (Ours)"
        )
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES[:-1]))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--classifier-seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "external_baselines",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "external_model_comparison",
    )
    parser.add_argument(
        "--afdb-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "afdb",
    )
    parser.add_argument(
        "--ltafdb-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ltafdb",
    )
    parser.add_argument(
        "--cinc-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "cinc2017",
    )
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runs_root = args.runs_root.resolve()
    results_root = args.results_root.resolve()
    rows: list[dict[str, Any]] = []

    for model in args.models:
        for seed in args.seeds:
            run_dir = _external_run(runs_root, model, seed)
            result_dir = results_root / model / f"seed_{seed}"
            generated = _generated_archive(runs_root, model, seed)

            if "train" in args.stages and model in MODULES:
                complete = run_dir / "training_complete.json"
                if args.skip_existing and complete.exists():
                    print(f"SKIP training: {complete}")
                else:
                    _run(
                        _model_command(model, "train", run_dir, seed, args.device),
                        args.dry_run,
                    )

            if "generate" in args.stages and model != "ours":
                if args.skip_existing and generated.exists():
                    print(f"SKIP generation: {generated}")
                elif model == "ecgsyn":
                    condition_archive = _ours_archive(seed)
                    _run(
                        [
                            sys.executable,
                            str(PROJECT_ROOT / "scripts" / "generate_ecgsyn.py"),
                            "--conditions-npz",
                            str(condition_archive),
                            "--output",
                            str(generated),
                            "--seed",
                            str(seed),
                        ],
                        args.dry_run,
                    )
                else:
                    _run(
                        _model_command(model, "generate", run_dir, seed, args.device),
                        args.dry_run,
                    )

            quality = result_dir / "afdb_quality.json"
            if "evaluate" in args.stages:
                if args.skip_existing and quality.exists():
                    print(f"SKIP quality: {quality}")
                else:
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

            rhythm = result_dir / "rhythm_coverage" / "rhythm_coverage.json"
            if "rhythm" in args.stages:
                if args.skip_existing and rhythm.exists():
                    print(f"SKIP rhythm: {rhythm}")
                else:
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
                            str(rhythm.parent),
                            "--maximum",
                            str(args.maximum),
                            "--seed",
                            str(seed),
                        ],
                        args.dry_run,
                    )

            if "tstr" in args.stages:
                _run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "run_tstr_multiseed.py"),
                        "--cinc-root",
                        str(args.cinc_root.resolve()),
                        "--generated",
                        str(generated),
                        "--output-dir",
                        str(result_dir / "tstr"),
                        "--seeds",
                        *[str(value) for value in args.classifier_seeds],
                        "--device",
                        args.device,
                        *( ["--skip-existing"] if args.skip_existing else [] ),
                        *( ["--dry-run"] if args.dry_run else [] ),
                    ],
                    args.dry_run,
                )

            if not args.dry_run and quality.exists() and rhythm.exists():
                row: dict[str, Any] = {"model": model, "seed": seed}
                _flatten("quality", _read_json(quality), row)
                _flatten("rhythm", _read_json(rhythm), row)
                rows.append(row)

    if rows:
        results_root.mkdir(parents=True, exist_ok=True)
        _write_csv(results_root / "summary_per_seed.csv", rows)
        _write_aggregate(results_root / "summary_mean_ci95.csv", rows)
        print(f"summaries written under {results_root}")


if __name__ == "__main__":
    main()
