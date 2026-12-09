from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _style_axis(axis: plt.Axes, duration: float, y_limit: float, code: str) -> None:
    axis.set_xlim(0.0, duration)
    axis.set_ylim(-y_limit, y_limit)
    axis.set_title(code, loc="left", fontsize=10, fontweight="bold")
    axis.set_ylabel("mV")
    axis.set_xticks(np.arange(0.0, duration + 1e-6, 1.0))
    axis.set_xticks(np.arange(0.0, duration + 1e-6, 0.2), minor=True)
    axis.set_yticks(np.arange(-y_limit, y_limit + 1e-6, 0.5))
    axis.set_yticks(np.arange(-y_limit, y_limit + 1e-6, 0.1), minor=True)
    axis.grid(which="major", color="#e7a1a1", linewidth=0.55, alpha=0.65)
    axis.grid(which="minor", color="#f3cccc", linewidth=0.30, alpha=0.55)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a source-blinded real/generated ECG review book")
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--real-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "afdb")
    parser.add_argument("--real-split", default="external")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "blind_review")
    parser.add_argument("--num-per-source", type=int, default=25)
    parser.add_argument("--traces-per-page", type=int, default=4)
    parser.add_argument("--y-limit-mv", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    archive = np.load(args.generated)
    generated = np.asarray(archive["signals"], dtype=np.float32)
    scale = float(archive["amplitude_scale_mv"])
    fs = float(archive["fs"])
    real = np.load(args.real_root / args.real_split / "signals.npy", mmap_mode="r")
    if real.shape[1] != generated.shape[1]:
        raise ValueError("Real and generated signals must have the same length")

    number = min(args.num_per_source, len(real), len(generated))
    rng = np.random.default_rng(args.seed)
    real_indices = rng.choice(len(real), number, replace=False)
    generated_indices = rng.choice(len(generated), number, replace=False)
    records = [
        {"source": "real", "source_index": int(index), "signal": np.asarray(real[index]) * scale}
        for index in real_indices
    ]
    records.extend(
        {
            "source": "generated",
            "source_index": int(index),
            "signal": generated[index] * scale,
        }
        for index in generated_indices
    )
    order = rng.permutation(len(records))
    records = [records[index] for index in order]
    for index, record in enumerate(records, start=1):
        record["code"] = f"ECG-{index:03d}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    key_path = args.output_dir / "answer_key.csv"
    with key_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["code", "source", "source_index"])
        writer.writeheader()
        writer.writerows(
            {key: record[key] for key in writer.fieldnames} for record in records
        )

    sheet_path = args.output_dir / "reviewer_scores.csv"
    with sheet_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "reviewer_id",
            "code",
            "af_likeness_1_to_5",
            "physiological_plausibility_1_to_5",
            "artifact_1_to_5",
            "guessed_source_real_or_synthetic",
            "comments",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({"code": record["code"]})

    duration = generated.shape[1] / fs
    time = np.arange(generated.shape[1]) / fs
    pdf_path = args.output_dir / "blind_ecg_book.pdf"
    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(records), args.traces_per_page):
            page = records[start : start + args.traces_per_page]
            fig, axes = plt.subplots(
                len(page),
                1,
                figsize=(11.7, 2.25 * len(page)),
                squeeze=False,
            )
            for axis, record in zip(axes[:, 0], page):
                axis.plot(time, record["signal"], color="black", linewidth=0.65)
                _style_axis(axis, duration, args.y_limit_mv, str(record["code"]))
            axes[-1, 0].set_xlabel("Time (s)")
            fig.tight_layout()
            pdf.savefig(fig, dpi=180)
            plt.close(fig)

    instructions = (
        "Blinded AF ECG review\n"
        "1. Review the PDF without opening answer_key.csv.\n"
        "2. Score AF likeness and physiological plausibility from 1 (poor) to 5 (excellent).\n"
        "3. Score artifact severity from 1 (none) to 5 (severe).\n"
        "4. Guess real/generated only after assigning clinical scores.\n"
        "5. Use at least two independent reviewers when possible.\n"
        "6. Keep answer_key.csv hidden until every score sheet is locked.\n"
    )
    (args.output_dir / "INSTRUCTIONS.txt").write_text(instructions, encoding="utf-8")
    print(f"blind PDF: {pdf_path}")
    print(f"review sheet: {sheet_path}")
    print(f"keep hidden: {key_path}")


if __name__ == "__main__":
    main()
