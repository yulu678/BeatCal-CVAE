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


def _aligned_segment(
    signal_mv: np.ndarray,
    fs: float,
    duration_seconds: float,
    anchor_seconds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signal_mv = np.asarray(signal_mv, dtype=np.float32)
    peaks = detect_r_peaks(signal_mv, fs)
    length = min(len(signal_mv), int(round(duration_seconds * fs)))
    anchor = min(length - 1, max(0, int(round(anchor_seconds * fs))))
    possible = peaks[(peaks >= anchor) & (peaks + length - anchor <= len(signal_mv))]
    if possible.size:
        chosen = int(possible[np.argmin(np.abs(possible - len(signal_mv) / 2.0))])
        start = chosen - anchor
    else:
        start = max(0, (len(signal_mv) - length) // 2)
    stop = start + length
    local_peaks = peaks[(peaks >= start) & (peaks < stop)] - start
    return signal_mv[start:stop], np.asarray(local_peaks, dtype=int), peaks


def _prepare_signals(
    signals: np.ndarray,
    fs: float,
    scale: float,
    duration_seconds: float,
    anchor_seconds: float,
    label: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    segments: list[np.ndarray] = []
    rows: dict[str, list[float]] = {
        "hr_bpm": [],
        "rr_cv": [],
        "qrs_prominence_mv": [],
        "qrs_polarity": [],
        "peak_count": [],
    }
    for index, signal in enumerate(signals):
        signal_mv = np.asarray(signal, dtype=np.float32) * scale
        segment, _, peaks = _aligned_segment(
            signal_mv, fs, duration_seconds, anchor_seconds
        )
        features, _ = extract_window_features(signal_mv, fs, peaks)
        morphology = qrs_local_morphology_targets(signal_mv, peaks, fs)
        segments.append(segment)
        rows["hr_bpm"].append(float(features.mean_hr))
        rows["rr_cv"].append(float(features.rr_cv))
        rows["qrs_prominence_mv"].append(float(morphology[0]))
        rows["qrs_polarity"].append(float(morphology[1]))
        rows["peak_count"].append(float(len(peaks)))
        if (index + 1) % 1000 == 0:
            print(f"prepared {index + 1}/{len(signals)} {label} signals", flush=True)
    return np.asarray(segments, dtype=np.float32), {
        name: np.asarray(values, dtype=float) for name, values in rows.items()
    }


def _block_average(signals: np.ndarray, factor: int) -> np.ndarray:
    usable = (signals.shape[1] // factor) * factor
    return signals[:, :usable].reshape(len(signals), -1, factor).mean(axis=2)


def _top_waveform_candidates(
    generated: np.ndarray,
    real: np.ndarray,
    top_k: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    real_norm = np.sum(real * real, axis=1)
    real_centered = real - real.mean(axis=1, keepdims=True)
    real_centered /= np.maximum(
        np.sqrt(np.sum(real_centered * real_centered, axis=1, keepdims=True)),
        1e-12,
    )
    generated_indices: list[np.ndarray] = []
    real_indices: list[np.ndarray] = []
    squared_distances: list[np.ndarray] = []
    for start in range(0, len(generated), chunk_size):
        stop = min(len(generated), start + chunk_size)
        batch = generated[start:stop]
        distances = (
            np.sum(batch * batch, axis=1)[:, None]
            + real_norm[None, :]
            - 2.0 * batch @ real.T
        )
        distances = np.maximum(distances, 0.0)
        nearest = np.argpartition(distances, kth=top_k - 1, axis=1)[:, :top_k]
        batch_centered = batch - batch.mean(axis=1, keepdims=True)
        batch_centered /= np.maximum(
            np.sqrt(
                np.sum(batch_centered * batch_centered, axis=1, keepdims=True)
            ),
            1e-12,
        )
        correlations = batch_centered @ real_centered.T
        nearest_correlation = np.argpartition(
            -correlations, kth=top_k - 1, axis=1
        )[:, :top_k]
        nearest = np.concatenate([nearest, nearest_correlation], axis=1)
        local_rows = np.arange(stop - start)[:, None]
        local_distances = distances[local_rows, nearest]
        generated_indices.append(
            np.repeat(np.arange(start, stop, dtype=int), 2 * top_k)
        )
        real_indices.append(nearest.reshape(-1))
        squared_distances.append(local_distances.reshape(-1))
        print(f"searched {stop}/{len(generated)} generated signals", flush=True)
    return (
        np.concatenate(generated_indices),
        np.concatenate(real_indices),
        np.concatenate(squared_distances),
    )


def _percentile_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    if len(values) > 1:
        ranks /= len(values) - 1
    return ranks


def _select_closest_pair(
    real_segments: np.ndarray,
    generated_segments: np.ndarray,
    real_features: dict[str, np.ndarray],
    generated_features: dict[str, np.ndarray],
    downsample_factor: int,
    top_k: int,
    chunk_size: int,
) -> tuple[int, int, dict[str, float]]:
    real_search = _block_average(real_segments, downsample_factor)
    generated_search = _block_average(generated_segments, downsample_factor)
    generated_index, real_index, search_squared_distance = _top_waveform_candidates(
        generated_search, real_search, top_k, chunk_size
    )

    real_candidate = real_segments[real_index]
    generated_candidate = generated_segments[generated_index]
    residual = generated_candidate - real_candidate
    rmse = np.sqrt(np.mean(residual * residual, axis=1))
    mae = np.mean(np.abs(residual), axis=1)
    real_centered = real_candidate - real_candidate.mean(axis=1, keepdims=True)
    generated_centered = generated_candidate - generated_candidate.mean(
        axis=1, keepdims=True
    )
    denominator = np.sqrt(
        np.sum(real_centered * real_centered, axis=1)
        * np.sum(generated_centered * generated_centered, axis=1)
    )
    correlation = np.sum(real_centered * generated_centered, axis=1) / np.maximum(
        denominator, 1e-12
    )
    joint_range = 0.5 * (
        np.ptp(real_candidate, axis=1) + np.ptp(generated_candidate, axis=1)
    )
    nrmse = rmse / np.maximum(joint_range, 1e-6)
    hr_error = np.abs(
        generated_features["hr_bpm"][generated_index]
        - real_features["hr_bpm"][real_index]
    )
    rr_cv_error = np.abs(
        generated_features["rr_cv"][generated_index]
        - real_features["rr_cv"][real_index]
    )
    qrs_ratio_error = np.abs(
        np.log(
            np.maximum(
                generated_features["qrs_prominence_mv"][generated_index], 1e-8
            )
            / np.maximum(real_features["qrs_prominence_mv"][real_index], 1e-8)
        )
    )
    valid = (
        (real_features["peak_count"][real_index] >= 4)
        & (generated_features["peak_count"][generated_index] >= 4)
        & (
            real_features["qrs_polarity"][real_index]
            == generated_features["qrs_polarity"][generated_index]
        )
        & np.isfinite(correlation)
        & np.isfinite(nrmse)
        & np.isfinite(qrs_ratio_error)
        & (hr_error <= 5.0)
        & (rr_cv_error <= 0.05)
        & (
            real_features["qrs_prominence_mv"][real_index]
            >= 0.10
        )
        & (
            generated_features["qrs_prominence_mv"][generated_index]
            >= 0.10
        )
    )
    valid_indices = np.flatnonzero(valid)
    if not valid_indices.size:
        raise ValueError("No valid waveform-nearest-neighbour pair was found")

    score = np.full(len(rmse), np.inf, dtype=float)
    local_score = (
        0.25 * _percentile_rank(rmse[valid])
        + 0.40 * _percentile_rank(1.0 - correlation[valid])
        + 0.15 * _percentile_rank(nrmse[valid])
        + 0.075 * _percentile_rank(hr_error[valid])
        + 0.075 * _percentile_rank(rr_cv_error[valid])
        + 0.05 * _percentile_rank(qrs_ratio_error[valid])
    )
    score[valid_indices] = local_score
    selected = int(valid_indices[np.argmin(score[valid_indices])])
    real_selected = int(real_index[selected])
    generated_selected = int(generated_index[selected])
    metrics = {
        "selection_score": float(score[selected]),
        "search_rmse_mv": float(
            math.sqrt(search_squared_distance[selected] / real_search.shape[1])
        ),
        "rmse_mv": float(rmse[selected]),
        "mae_mv": float(mae[selected]),
        "nrmse_joint_range": float(nrmse[selected]),
        "pearson_r": float(correlation[selected]),
        "real_hr_bpm": float(real_features["hr_bpm"][real_selected]),
        "generated_hr_bpm": float(
            generated_features["hr_bpm"][generated_selected]
        ),
        "hr_absolute_error_bpm": float(hr_error[selected]),
        "real_rr_cv": float(real_features["rr_cv"][real_selected]),
        "generated_rr_cv": float(
            generated_features["rr_cv"][generated_selected]
        ),
        "rr_cv_absolute_error": float(rr_cv_error[selected]),
        "real_qrs_prominence_mv": float(
            real_features["qrs_prominence_mv"][real_selected]
        ),
        "generated_qrs_prominence_mv": float(
            generated_features["qrs_prominence_mv"][generated_selected]
        ),
        "qrs_log_ratio_error": float(qrs_ratio_error[selected]),
    }
    return real_selected, generated_selected, metrics


def _plot_pair(
    output_dir: Path,
    output_stem: str,
    real_segment: np.ndarray,
    generated_segment: np.ndarray,
    real_peaks: np.ndarray,
    generated_peaks: np.ndarray,
    fs: float,
    metrics: dict[str, float],
) -> None:
    length = min(len(real_segment), len(generated_segment))
    real_segment = real_segment[:length]
    generated_segment = generated_segment[:length]
    real_peaks = real_peaks[real_peaks < length]
    generated_peaks = generated_peaks[generated_peaks < length]
    time = np.arange(length) / fs
    y_limit = max(
        0.5,
        float(np.max(np.abs(np.concatenate([real_segment, generated_segment]))))
        * 1.08,
    )
    y_limit = math.ceil(y_limit * 2.0) / 2.0

    fig, axis = plt.subplots(figsize=(7.2, 3.45))
    axis.plot(
        time,
        real_segment,
        color="#202124",
        linewidth=0.95,
        label="Real",
        zorder=3,
    )
    axis.plot(
        time,
        generated_segment,
        color="#D55E00",
        linestyle=(0, (4.0, 2.0)),
        linewidth=1.05,
        alpha=0.92,
        label="Generated",
        zorder=4,
    )
    axis.scatter(
        real_peaks / fs,
        real_segment[real_peaks],
        s=10,
        marker="o",
        facecolors="white",
        edgecolors="#202124",
        linewidths=0.6,
        zorder=5,
    )
    axis.scatter(
        generated_peaks / fs,
        generated_segment[generated_peaks],
        s=12,
        marker="x",
        color="#D55E00",
        linewidths=0.8,
        zorder=6,
    )
    _ecg_grid(axis, length / fs, y_limit)
    axis.set_xlabel("Aligned time (s)", fontsize=9.5)
    axis.set_ylabel("Amplitude (mV)", fontsize=9.5)
    axis.tick_params(axis="both", which="major", labelsize=8.5)
    axis.set_title(
        "Real vs Generated AF ECG",
        pad=8,
        fontsize=10.5,
        fontweight="bold",
    )
    axis.legend(loc="upper right", frameon=False, ncol=2, fontsize=8.0)
    axis.text(
        0.012,
        0.965,
        (
            f"r={metrics['pearson_r']:.3f}   RMSE={metrics['rmse_mv']:.3f} mV   "
            f"10-s HR={metrics['real_hr_bpm']:.1f}/{metrics['generated_hr_bpm']:.1f} bpm   "
            f"RR-CV={metrics['real_rr_cv']:.3f}/{metrics['generated_rr_cv']:.3f}"
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#424242",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.82,
        },
        zorder=10,
    )
    axis.text(
        0.99,
        0.025,
        (
            "Best-case single-beat morphology; R peak aligned; no time warping or amplitude normalization"
            if length / fs <= 1.0
            else "Best waveform match; one R peak aligned; no time warping or amplitude normalization"
        ),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.7,
        color="#616161",
        style="italic",
        zorder=10,
    )
    fig.tight_layout()
    _save_figure(fig, output_dir, output_stem)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find and plot the closest raw-mV real/generated ECG pair"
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
        "--real",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "afdb" / "external" / "signals.npy",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "final_paper_package" / "figures",
    )
    parser.add_argument(
        "--output-stem",
        default="figure_real_generated_ecg_closest",
    )
    parser.add_argument("--duration-seconds", type=float, default=3.0)
    parser.add_argument("--anchor-seconds", type=float, default=0.6)
    parser.add_argument("--downsample-factor", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=128)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    real_all = np.load(args.real.resolve(), mmap_mode="r")
    with np.load(args.generated.resolve()) as archive:
        generated_all = np.asarray(archive["signals"], dtype=np.float32)
        fs = float(np.asarray(archive["fs"]).reshape(-1)[0])
        scale = float(np.asarray(archive["amplitude_scale_mv"]).reshape(-1)[0])
        conditions = (
            np.asarray(archive["conditions_physical"], dtype=float)
            if "conditions_physical" in archive.files
            else None
        )

    real_segments, real_features = _prepare_signals(
        real_all,
        fs,
        scale,
        args.duration_seconds,
        args.anchor_seconds,
        "real",
    )
    generated_segments, generated_features = _prepare_signals(
        generated_all,
        fs,
        scale,
        args.duration_seconds,
        args.anchor_seconds,
        "generated",
    )
    real_index, generated_index, metrics = _select_closest_pair(
        real_segments,
        generated_segments,
        real_features,
        generated_features,
        args.downsample_factor,
        args.top_k,
        args.chunk_size,
    )
    real_segment, real_peaks, _ = _aligned_segment(
        np.asarray(real_all[real_index], dtype=np.float32) * scale,
        fs,
        args.duration_seconds,
        args.anchor_seconds,
    )
    generated_segment, generated_peaks, _ = _aligned_segment(
        generated_all[generated_index] * scale,
        fs,
        args.duration_seconds,
        args.anchor_seconds,
    )
    output_dir = args.output_dir.resolve()
    _plot_pair(
        output_dir,
        args.output_stem,
        real_segment,
        generated_segment,
        real_peaks,
        generated_peaks,
        fs,
        metrics,
    )
    metadata: dict[str, object] = {
        "selection_scope": (
            f"best waveform match across {len(generated_all)} generated x "
            f"{len(real_all)} real AFDB external windows"
        ),
        "selection_rule": (
            "Single R-peak alignment, no time warping, no amplitude normalization; "
            "weighted ranks of raw-mV RMSE, correlation, NRMSE, HR, RR-CV and "
            "QRS-prominence ratio among nearest waveform candidates"
        ),
        "real_external_index": int(real_index),
        "generated_archive_index": int(generated_index),
        "sampling_frequency_hz": fs,
        "amplitude_scale_mv": scale,
        "display_duration_seconds": float(args.duration_seconds),
        "comparison_scope": (
            "best-case single-beat local morphology"
            if args.duration_seconds <= 1.0
            else "best-case short-window waveform"
        ),
        "r_peak_anchor_seconds": float(args.anchor_seconds),
        "metrics": metrics,
    }
    if conditions is not None:
        names = [
            "target_hr_bpm",
            "target_rr_cv",
            "target_fwave_hz",
            "target_amplitude_mv",
            "target_noise_mv",
        ]
        metadata["generation_conditions"] = {
            name: float(value)
            for name, value in zip(names, conditions[generated_index])
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{args.output_stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Wrote {args.output_stem}.png/.pdf and metadata to {output_dir}"
    )


if __name__ == "__main__":
    main()
