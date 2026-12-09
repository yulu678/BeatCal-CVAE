from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _tstr_value(path: Path, mode: str) -> float:
    with path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if row.get("mode") == mode and row.get("metric") == "macro_f1"
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected one macro_f1 row for mode={mode} in {path}")
    return float(selected[0]["mean"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the pre-registered V5.4.1 seed-42 promotion gates"
    )
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--rhythm", type=Path)
    parser.add_argument("--reference-rhythm", type=Path)
    parser.add_argument("--tstr-summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qrs-median-ratio-low", type=float, default=0.80)
    parser.add_argument("--qrs-median-ratio-high", type=float, default=1.20)
    parser.add_argument("--tail-ratio-high", type=float, default=1.25)
    parser.add_argument("--rhythm-relative-tolerance", type=float, default=0.10)
    parser.add_argument("--augmented-macro-f1", type=float, default=0.930878)
    parser.add_argument("--low-augmented-macro-f1", type=float, default=0.848400)
    args = parser.parse_args()

    audit = _read_json(args.audit)
    checks: dict[str, dict[str, Any]] = {}

    schedule = audit.get("rhythm_schedule_check") or {}
    checks["internal_rhythm_schedule_unchanged"] = {
        "passed": bool(schedule.get("unchanged", False)),
        "value": schedule,
    }

    prominence = audit["qrs_prominence_mv"]
    real_p50 = float(prominence["real"]["p50"])
    generated_p50 = float(prominence["generated"]["p50"])
    median_ratio = generated_p50 / max(real_p50, 1e-8)
    checks["qrs_prominence_median_ratio"] = {
        "passed": (
            args.qrs_median_ratio_low
            <= median_ratio
            <= args.qrs_median_ratio_high
        ),
        "value": median_ratio,
        "range": [args.qrs_median_ratio_low, args.qrs_median_ratio_high],
    }

    tail_ratios: dict[str, float] = {}
    tail_passed = True
    for quantile in ("p90", "p99"):
        ratio = float(prominence["generated"][quantile]) / max(
            float(prominence["real"][quantile]), 1e-8
        )
        tail_ratios[quantile] = ratio
        tail_passed = tail_passed and ratio <= args.tail_ratio_high
    checks["qrs_high_tail_not_exploded"] = {
        "passed": tail_passed,
        "value": tail_ratios,
        "maximum": args.tail_ratio_high,
    }

    if bool(args.rhythm) != bool(args.reference_rhythm):
        raise ValueError("Provide both --rhythm and --reference-rhythm, or neither")
    if args.rhythm and args.reference_rhythm:
        rhythm = _read_json(args.rhythm)
        reference = _read_json(args.reference_rhythm)
        for metric in ("rr_cv", "rmssd_ms", "rr_lag1"):
            current = float(rhythm["distributions"][metric]["wasserstein"])
            baseline = float(
                reference["distributions"][metric]["wasserstein"]
            )
            limit = baseline * (1.0 + args.rhythm_relative_tolerance)
            checks[f"rhythm_{metric}_wasserstein"] = {
                "passed": current <= limit,
                "value": current,
                "reference": baseline,
                "maximum": limit,
            }

    if args.tstr_summary:
        augmented = _tstr_value(args.tstr_summary, "augmented")
        low_augmented = _tstr_value(
            args.tstr_summary, "low_real_augmented"
        )
        low_oversampled = _tstr_value(
            args.tstr_summary, "low_real_oversampled"
        )
        checks["tstr_augmented_macro_f1"] = {
            "passed": augmented >= args.augmented_macro_f1,
            "value": augmented,
            "minimum": args.augmented_macro_f1,
        }
        checks["tstr_low_augmented_macro_f1"] = {
            "passed": low_augmented >= args.low_augmented_macro_f1,
            "value": low_augmented,
            "minimum": args.low_augmented_macro_f1,
        }
        checks["tstr_low_augmented_beats_oversampling"] = {
            "passed": low_augmented > low_oversampled,
            "value": low_augmented - low_oversampled,
        }

    passed = all(bool(check["passed"]) for check in checks.values())
    report = {"passed": passed, "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"saved {args.output.resolve()}")
    if not passed:
        raise SystemExit("V5.4.1 promotion gate FAILED; do not run three seeds")
    print("V5.4.1 promotion gate PASSED")


if __name__ == "__main__":
    main()
