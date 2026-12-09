from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

from af_pinn_gen.data.signal_features import CONDITION_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _write_reference_conditions(reference: Path, output: Path) -> int:
    archive = np.load(reference)
    physical = np.asarray(archive["conditions_physical"], dtype=float)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CONDITION_NAMES)
        writer.writerows(physical)
    return len(physical)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the seed-42 V5.4.1b hard-QRS screen and stop before TSTR "
            "unless all morphology/rhythm gates pass"
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_4_morphology"
            / "formal"
            / "seed_42"
            / "best.pt"
        ),
    )
    parser.add_argument(
        "--reference-generated",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_4_morphology"
            / "formal"
            / "seed_42"
            / "generated_afdb_matched.npz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_4_1b_qrs"
            / "screen"
            / "seed_42"
        ),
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument(
        "--run-tstr",
        action="store_true",
        help="After the preliminary gates pass, run the three classifier seeds",
    )
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "calibrated.pt"
    conditions = output / "afdb_matched_conditions.csv"
    generated = output / "generated_afdb_matched.npz"
    audit = output / "morphology_audit.json"
    quality = output / "afdb_quality.json"
    rhythm_dir = output / "rhythm_coverage"
    rhythm = rhythm_dir / "rhythm_coverage.json"
    reference_rhythm_dir = output / "reference_v5_4_rhythm"
    reference_rhythm = reference_rhythm_dir / "rhythm_coverage.json"
    preliminary_gate = output / "preliminary_gate.json"

    reference_generated = args.reference_generated.resolve()
    if not reference_generated.exists():
        raise FileNotFoundError(
            f"Missing V5.4 seed-42 reference archive: {reference_generated}"
        )
    count = _write_reference_conditions(reference_generated, conditions)
    if count < args.maximum:
        raise ValueError(
            f"Reference contains {count} conditions, fewer than {args.maximum}"
        )

    if not (args.skip_existing and checkpoint.exists()):
        _run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "build_v5_4_1b_checkpoint.py"),
                "--source",
                str(args.source.resolve()),
                "--output",
                str(checkpoint),
            ]
        )
    if not (args.skip_existing and generated.exists()):
        _run(
            [
                sys.executable,
                "-u",
                "-m",
                "af_pinn_gen.generate",
                "--checkpoint",
                str(checkpoint),
                "--conditions",
                str(conditions),
                "--output",
                str(generated),
                "--seed",
                "42",
                "--device",
                args.device,
            ]
        )

    _run(
        [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "audit_v5_4_morphology.py"),
            "--generated",
            str(generated),
            "--real-root",
            str(args.afdb_root.resolve()),
            "--real-split",
            "external",
            "--reference-generated",
            str(reference_generated),
            "--maximum",
            str(args.maximum),
            "--seed",
            "42",
            "--ratio-floor",
            "2.0",
            "--output",
            str(audit),
            "--require-unchanged-rhythm",
        ]
    )
    if not (args.skip_existing and rhythm.exists()):
        _run(
            [
                sys.executable,
                "-u",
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
                "42",
            ]
        )
    if not (args.skip_existing and reference_rhythm.exists()):
        _run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "analyze_rhythm_coverage.py"),
                "--generated",
                str(reference_generated),
                "--real-root",
                str(args.afdb_root.resolve()),
                "--real-split",
                "external",
                "--output-dir",
                str(reference_rhythm_dir),
                "--maximum",
                str(args.maximum),
                "--seed",
                "42",
            ]
        )
    if not (args.skip_existing and quality.exists()):
        _run(
            [
                sys.executable,
                "-u",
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
                "42",
                "--output",
                str(quality),
            ]
        )

    _run(
        [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "gate_v5_4_1.py"),
            "--audit",
            str(audit),
            "--rhythm",
            str(rhythm),
            "--reference-rhythm",
            str(reference_rhythm),
            "--output",
            str(preliminary_gate),
        ]
    )

    if args.run_tstr:
        tstr_dir = output / "tstr"
        _run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "run_tstr_multiseed.py"),
                "--cinc-root",
                str(args.cinc_root.resolve()),
                "--generated",
                str(generated),
                "--output-dir",
                str(tstr_dir),
                "--seeds",
                "42",
                "123",
                "2026",
                "--epochs",
                "25",
                "--batch-size",
                "64",
                "--low-real-fraction",
                "0.10",
                "--device",
                args.device,
                "--skip-existing",
            ]
        )
        _run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "gate_v5_4_1.py"),
                "--audit",
                str(audit),
                "--rhythm",
                str(rhythm),
                "--reference-rhythm",
                str(reference_rhythm),
                "--tstr-summary",
                str(tstr_dir / "summary_mean_ci95.csv"),
                "--output",
                str(output / "final_gate.json"),
            ]
        )

    print(f"V5.4.1b seed-42 screen completed under {output}")


if __name__ == "__main__":
    main()
