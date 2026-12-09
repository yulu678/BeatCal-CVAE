from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from af_pinn_gen.data.signal_features import (
    detect_r_peaks,
    extract_window_features,
    qrs_local_morphology_targets,
)
from build_final_paper_package import PROJECT_ROOT, _ecg_grid, _save_figure
from find_closest_real_generated_ecg import _aligned_segment


METHOD_PATHS = {
    "Modified AF-ECGSYN": (
        PROJECT_ROOT
        / "runs"
        / "comparison_baselines"
        / "ecgsyn"
        / "seed_42"
        / "generated_afdb_matched.npz"
    ),
    "Plain conditional CVAE": (
        PROJECT_ROOT
        / "runs"
        / "paper_ablations"
        / "plain_cvae"
        / "seed_42"
        / "generated_afdb_matched.npz"
    ),
    "Conditional WGAN-GP": (
        PROJECT_ROOT
        / "runs"
        / "comparison_baselines"
        / "wgan_gp"
        / "seed_42"
        / "generated_afdb_matched.npz"
    ),
    "Ours": (
        PROJECT_ROOT
        / "runs"
        / "paper_v5_3_curriculum"
        / "rpeak_offset_full"
        / "seed_42"
        / "generated_afdb_matched.npz"
    ),
}


def _load_method(
    path: Path,
    index: int,
    duration_seconds: float,
    anchor_seconds: float,
) -> dict[str, object]:
    with np.load(path.resolve()) as archive:
        if index < 0 or index >= len(archive["signals"]):
            raise IndexError(f"Index {index} is outside {path}")
        signal = np.asarray(archive["signals"][index], dtype=np.float32)
        fs = float(np.asarray(archive["fs"]).reshape(-1)[0])
        scale = float(np.asarray(archive["amplitude_scale_mv"]).reshape(-1)[0])
        physical = np.asarray(archive["conditions_physical"][index], dtype=float)
        condition_names = [str(value) for value in archive["condition_names"]]

    signal_mv = signal * scale
    peaks = detect_r_peaks(signal_mv, fs)
    features, _ = extract_window_features(signal_mv, fs, peaks)
    morphology = qrs_local_morphology_targets(signal_mv, peaks, fs)
    segment, segment_peaks, _ = _aligned_segment(
        signal_mv,
        fs,
        duration_seconds,
        anchor_seconds,
    )
    return {
        "path": str(path.resolve()),
        "fs": fs,
        "scale": scale,
        "condition_names": condition_names,
        "conditions_physical": physical,
        "segment": segment,
        "segment_peaks": segment_peaks,
        "metrics": {
            "heart_rate_bpm": float(features.mean_hr),
            "rr_cv": float(features.rr_cv),
            "qrs_prominence_mv": float(morphology[0]),
            "r_peaks_10s": int(len(peaks)),
            "r_peaks_displayed": int(len(segment_peaks)),
        },
    }


def _rounded_limit(*segments: np.ndarray) -> float:
    maximum = float(np.max(np.abs(np.concatenate(segments))))
    limit = max(0.5, 1.08 * maximum)
    step = 0.5 if limit >= 1.0 else 0.2
    return math.ceil(limit / step) * step


def _metric_line(label: str, record: dict[str, object]) -> str:
    metrics = record["metrics"]
    assert isinstance(metrics, dict)
    return (
        f"{label}: HR={metrics['heart_rate_bpm']:.1f} bpm, "
        f"RR-CV={metrics['rr_cv']:.3f}, "
        f"QRS={metrics['qrs_prominence_mv']:.3f} mV"
    )


def _plot(
    records: dict[str, dict[str, object]],
    output_dir: Path,
    output_stem: str,
    archive_index: int,
) -> None:
    ours = records["Ours"]
    ours_segment = np.asarray(ours["segment"])
    ours_peaks = np.asarray(ours["segment_peaks"], dtype=int)
    fs = float(ours["fs"])
    time = np.arange(len(ours_segment)) / fs
    comparisons = [
        "Modified AF-ECGSYN",
        "Plain conditional CVAE",
        "Conditional WGAN-GP",
    ]
    letters = ["a", "b", "c"]

    fig, axes = plt.subplots(3, 1, figsize=(7.3, 7.05), sharex=True)
    for axis, method, letter in zip(axes, comparisons, letters):
        baseline = records[method]
        baseline_segment = np.asarray(baseline["segment"])
        baseline_peaks = np.asarray(baseline["segment_peaks"], dtype=int)
        length = min(len(time), len(baseline_segment), len(ours_segment))
        local_time = time[:length]
        baseline_segment = baseline_segment[:length]
        local_ours = ours_segment[:length]
        baseline_peaks = baseline_peaks[baseline_peaks < length]
        local_ours_peaks = ours_peaks[ours_peaks < length]

        axis.plot(
            local_time,
            baseline_segment,
            color="#202124",
            linewidth=0.92,
            label=method,
            zorder=3,
        )
        axis.plot(
            local_time,
            local_ours,
            color="#D55E00",
            linestyle=(0, (4.0, 2.0)),
            linewidth=1.02,
            alpha=0.92,
            label="Ours",
            zorder=4,
        )
        axis.scatter(
            baseline_peaks / fs,
            baseline_segment[baseline_peaks],
            s=9,
            marker="o",
            facecolors="white",
            edgecolors="#202124",
            linewidths=0.55,
            zorder=5,
        )
        axis.scatter(
            local_ours_peaks / fs,
            local_ours[local_ours_peaks],
            s=11,
            marker="x",
            color="#D55E00",
            linewidths=0.75,
            zorder=6,
        )
        y_limit = _rounded_limit(baseline_segment, local_ours)
        _ecg_grid(axis, length / fs, y_limit)
        if y_limit >= 3.0:
            axis.set_yticks(np.arange(-y_limit, y_limit + 1e-6, 1.0))
            axis.set_yticks(np.arange(-y_limit, y_limit + 1e-6, 0.2), minor=True)
        axis.tick_params(axis="both", which="major", labelsize=7.7)
        axis.set_title(
            f"({letter}) {method} vs Ours",
            loc="left",
            pad=4,
            fontsize=8.8,
            fontweight="bold",
        )
        axis.legend(loc="upper right", frameon=False, ncol=2, fontsize=7.1)
        axis.text(
            0.012,
            0.94,
            _metric_line(method, baseline) + "\n" + _metric_line("Ours", ours),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.25,
            color="#424242",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
            zorder=10,
        )

    condition = {
        name: float(value)
        for name, value in zip(
            ours["condition_names"],
            np.asarray(ours["conditions_physical"]),
        )
    }
    fig.suptitle(
        "Generated AF ECG Comparison",
        fontsize=11.2,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.957,
        (
            f"Same condition: target HR={condition['mean_hr']:.1f} bpm, "
            f"RR-CV={condition['rr_cv']:.3f}, "
            f"f-wave={condition['fwave_hz']:.2f} Hz"
        ),
        ha="center",
        va="top",
        fontsize=7.4,
        color="#424242",
    )
    fig.supylabel("Amplitude (mV)", x=0.012, fontsize=9.2)
    axes[-1].set_xlabel("Aligned time (s)", fontsize=9.2)
    fig.text(
        0.99,
        0.008,
        (
            f"Archive index {archive_index}; one R peak aligned per trace; "
            "raw mV; no time warping or amplitude normalization; panel-specific y-axes"
        ),
        ha="right",
        va="bottom",
        fontsize=6.2,
        color="#616161",
        style="italic",
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.91, bottom=0.075, hspace=0.30)
    _save_figure(fig, output_dir, output_stem)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot condition-matched generated baselines against the selected Ours waveform"
    )
    parser.add_argument("--archive-index", type=int, default=1299)
    parser.add_argument("--duration-seconds", type=float, default=3.0)
    parser.add_argument("--anchor-seconds", type=float, default=0.6)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "final_paper_package" / "figures",
    )
    parser.add_argument(
        "--output-stem",
        default="figure_baselines_vs_ours_ecg_3s",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    records = {
        method: _load_method(
            path,
            args.archive_index,
            args.duration_seconds,
            args.anchor_seconds,
        )
        for method, path in METHOD_PATHS.items()
    }

    reference = records["Ours"]
    reference_conditions = np.asarray(reference["conditions_physical"])
    reference_fs = float(reference["fs"])
    reference_scale = float(reference["scale"])
    for method, record in records.items():
        if not np.array_equal(
            np.asarray(record["conditions_physical"]), reference_conditions
        ):
            raise ValueError(f"Condition mismatch for {method}")
        if float(record["fs"]) != reference_fs:
            raise ValueError(f"Sampling-rate mismatch for {method}")
        if float(record["scale"]) != reference_scale:
            raise ValueError(f"Amplitude-scale mismatch for {method}")

    output_dir = args.output_dir.resolve()
    _plot(records, output_dir, args.output_stem, args.archive_index)
    metadata = {
        "comparison_scope": "condition-matched qualitative generated-waveform comparison",
        "archive_index": int(args.archive_index),
        "display_duration_seconds": float(args.duration_seconds),
        "r_peak_anchor_seconds": float(args.anchor_seconds),
        "sampling_frequency_hz": reference_fs,
        "amplitude_scale_mv": reference_scale,
        "conditions_physical": {
            name: float(value)
            for name, value in zip(
                reference["condition_names"],
                reference_conditions,
            )
        },
        "alignment": (
            "One detected R peak aligned independently per trace; no time warping "
            "and no amplitude normalization"
        ),
        "selection_disclosure": (
            "Archive index 1299 is retained from the preceding Ours-versus-real "
            "best-waveform search. The identical archive index and conditioning "
            "row are used for every baseline; this is a qualitative selected case, "
            "not a population-level superiority estimate."
        ),
        "panel_y_axes": "Panel-specific symmetric raw-mV limits include all displayed samples",
        "methods": {
            method: {
                "source": record["path"],
                **record["metrics"],
            }
            for method, record in records.items()
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{args.output_stem}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Wrote {args.output_stem}.png/.pdf and metadata to {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
