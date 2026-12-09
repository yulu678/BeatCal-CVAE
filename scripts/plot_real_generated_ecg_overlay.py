from __future__ import annotations

import argparse
from pathlib import Path

from build_final_paper_package import (
    PROJECT_ROOT,
    _load_matched_signal_pairs,
    _plot_ecg_overlay,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a publication-ready, single-axis overlay of a condition-matched "
            "real AFDB ECG and V5.3 generated ECG"
        )
    )
    parser.add_argument(
        "--generated",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_3_curriculum"
            / "rpeak_offset_full"
            / "seed_42"
            / "generated_afdb_matched.npz"
        ),
    )
    parser.add_argument(
        "--real-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "afdb",
    )
    parser.add_argument("--real-split", default="external")
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--selection",
        choices=["representative", "best"],
        default="representative",
        help=(
            "Use a median representative pair or an explicitly labelled automatic "
            "best-case pair"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "final_paper_package" / "figures",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    (
        real,
        generated,
        real_source_indices,
        generated_indices,
        conditions_physical,
        fs,
        scale,
    ) = _load_matched_signal_pairs(
        args.generated.resolve(),
        args.real_root.resolve(),
        args.real_split,
        args.maximum,
        args.seed,
    )
    _plot_ecg_overlay(
        output_dir,
        real,
        generated,
        real_source_indices,
        generated_indices,
        conditions_physical,
        fs,
        scale,
        args.selection,
    )
    stem = (
        "figure_real_generated_ecg_overlay_best"
        if args.selection == "best"
        else "figure_real_generated_ecg_overlay"
    )
    print(
        f"Wrote {stem}.png/.pdf and selection metadata to {output_dir}"
    )


if __name__ == "__main__":
    main()
