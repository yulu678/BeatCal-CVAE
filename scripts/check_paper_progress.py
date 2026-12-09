from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("plain_cvae", "no_pinn", "no_rr_calibration", "no_fwave", "full")
SEEDS = (42, 123, 2026)


def _exists(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _entry(name: str, required: list[Path]) -> dict[str, Any]:
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in required if not _exists(path)]
    return {
        "name": name,
        "complete": not missing,
        "required_files": len(required),
        "missing": missing,
    }


def build_report(root: Path) -> dict[str, Any]:
    ablation_root = root / "paper_ablations"
    training_files: list[Path] = []
    evaluation_files: list[Path] = []
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            run = ablation_root / experiment / f"seed_{seed}"
            training_files.extend([run / "best.pt", run / "training_complete.json"])
            evaluation_files.extend(
                [run / "generated_afdb_matched.npz", run / "afdb_matched_quality.json"]
            )
            if experiment != "plain_cvae":
                evaluation_files.append(run / "afdb_physics.json")
    evaluation_files.extend(
        [ablation_root / "summary_per_seed.csv", ablation_root / "summary_mean_ci95.csv"]
    )

    stages = [
        _entry("three_seed_fair_ablation_training", training_files),
        _entry("three_seed_ablation_evaluation", evaluation_files),
        _entry(
            "tstr_and_augmentation",
            [
                root / "tstr_v4" / "synthetic_af_4000.npz",
                root / "tstr_v4" / "all_results.json",
                root / "tstr_v4" / "summary_mean_ci95.csv",
                root / "tstr_v4" / "paired_deltas.csv",
            ],
        ),
        _entry(
            "real_real_privacy_reference",
            [root / "final_reports" / "privacy_with_real_reference.json"],
        ),
        _entry(
            "blind_review_kit",
            [
                root / "final_reports" / "blind_review" / "blind_ecg_book.pdf",
                root / "final_reports" / "blind_review" / "reviewer_scores.csv",
                root / "final_reports" / "blind_review" / "answer_key.csv",
            ],
        ),
        _entry(
            "blind_review_scored",
            [root / "final_reports" / "blind_review" / "summary.json"],
        ),
        _entry(
            "rr_dynamics_and_coverage",
            [
                root / "final_reports" / "rhythm_coverage" / "rhythm_coverage.json",
                root / "final_reports" / "rhythm_coverage" / "rhythm_distributions.png",
            ],
        ),
    ]
    completed = sum(int(stage["complete"]) for stage in stages)
    next_stage = next((stage["name"] for stage in stages if not stage["complete"]), None)
    return {
        "complete": completed == len(stages),
        "completed_stages": completed,
        "total_stages": len(stages),
        "next_stage": next_stage,
        "stages": stages,
        "wgan_gp_allowed": completed == len(stages),
        "note": (
            "WGAN-GP is only considered after all stages are complete and the results show "
            "good physiological control but poor realism/coverage. Completion alone is not a trigger."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit AF-PINN publication experiment progress")
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs" / "final_reports" / "paper_progress.json",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = build_report(args.runs_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    for stage in report["stages"]:
        mark = "PASS" if stage["complete"] else "PENDING"
        print(f"[{mark:7s}] {stage['name']}")
        for missing in stage["missing"][:3]:
            print(f"          missing: {missing}")
        if len(stage["missing"]) > 3:
            print(f"          ... and {len(stage['missing']) - 3} more")
    print(f"next_stage={report['next_stage']}")
    print(f"wgan_gp_allowed={report['wgan_gp_allowed']}")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
