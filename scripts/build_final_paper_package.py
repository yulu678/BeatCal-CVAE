from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from af_pinn_gen.data.signal_features import (
    detect_r_peaks,
    extract_window_features,
    qrs_local_morphology_targets,
    rr_statistics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUALITY_METRICS = {
    "MMD (lower is better)": "quality/mmd_rbf_features",
    "Frechet feature distance (lower is better)": "quality/frechet_features",
    "Feature density (higher is better)": "quality/density",
    "Feature coverage (higher is better)": "quality/coverage",
    "HR controllability MAE (bpm)": "quality/controllability/mean_hr/mae",
    "RR-CV controllability MAE": "quality/controllability/rr_cv/mae",
    "f-wave controllability MAE (Hz)": "quality/controllability/fwave_hz/mae",
}

RHYTHM_METRICS = {
    "RR-CV Wasserstein": "rhythm/distributions/rr_cv/wasserstein",
    "SDNN Wasserstein (ms)": "rhythm/distributions/sdnn_ms/wasserstein",
    "RMSSD Wasserstein (ms)": "rhythm/distributions/rmssd_ms/wasserstein",
    "RR sample entropy Wasserstein": (
        "rhythm/distributions/rr_sample_entropy/wasserstein"
    ),
    "pNN50 Wasserstein": "rhythm/distributions/pnn50/wasserstein",
    "RR lag-1 Wasserstein": "rhythm/distributions/rr_lag1/wasserstein",
    "Rhythm density (higher is better)": "rhythm/standardized_rhythm_density",
    "Rhythm coverage (higher is better)": "rhythm/standardized_rhythm_coverage",
}

TSTR_MODES = [
    "real",
    "synthetic",
    "augmented",
    "real_oversampled",
    "low_real",
    "low_real_augmented",
    "low_real_oversampled",
]

TSTR_MODE_LABELS = {
    "real": "Real",
    "synthetic": "Synthetic AF + real Normal",
    "augmented": "Real + synthetic AF",
    "real_oversampled": "Real AF oversampling",
    "low_real": "10% real",
    "low_real_augmented": "10% real + synthetic AF",
    "low_real_oversampled": "10% real AF oversampling",
}

GENERATOR_DEPENDENT_MODES = {
    "synthetic",
    "augmented",
    "low_real_augmented",
}

TSTR_METRICS = ["macro_f1", "auroc", "sensitivity", "specificity"]


def _finite_mean_std(values: Iterable[float]) -> tuple[float, float, int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return float("nan"), float("nan"), 0
    return (
        float(array.mean()),
        float(array.std(ddof=1)) if array.size > 1 else 0.0,
        int(array.size),
    )


def _format_mean_std(mean: float, std: float, digits: int = 3) -> str:
    if not np.isfinite(mean):
        return "NA"
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    fields = list(rows[0].keys())
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = [
        "| " + " | ".join(str(row.get(field, "")) for field in fields) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body]) + "\n"


def _latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
        "+/-": r"$\pm$",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def _latex_table(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    fields = list(rows[0].keys())
    alignment = "l" + "c" * (len(fields) - 1)
    lines = [
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(_latex_escape(field) for field in fields) + r" \\",
        r"\midrule",
    ]
    lines.extend(
        " & ".join(_latex_escape(row.get(field, "")) for field in fields) + r" \\"
        for row in rows
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _save_table_bundle(output_dir: Path, stem: str, rows: list[dict[str, Any]]) -> None:
    _write_csv(output_dir / f"{stem}.csv", rows)
    (output_dir / f"{stem}.md").write_text(
        _markdown_table(rows), encoding="utf-8"
    )
    (output_dir / f"{stem}.tex").write_text(
        _latex_table(rows), encoding="utf-8"
    )


def _load_aggregate(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing aggregate file: {path}\n"
            "Run the corresponding evaluation/aggregation step before building the paper package."
        )
    frame = pd.read_csv(path)
    required = {"experiment", "metric", "mean", "std"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame


def _aggregate_value(
    frame: pd.DataFrame,
    experiment: str,
    metric: str,
) -> tuple[float, float, int]:
    selected = frame[
        (frame["experiment"] == experiment) & (frame["metric"] == metric)
    ]
    if selected.empty:
        return float("nan"), float("nan"), 0
    row = selected.iloc[0]
    return float(row["mean"]), float(row["std"]), int(row.get("n", 0))


def _comparison_table(
    left_quality: pd.DataFrame,
    left_rhythm: pd.DataFrame,
    left_experiment: str,
    left_label: str,
    right_quality: pd.DataFrame,
    right_rhythm: pd.DataFrame,
    right_experiment: str,
    right_label: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, metric in QUALITY_METRICS.items():
        left = _aggregate_value(left_quality, left_experiment, metric)
        right = _aggregate_value(right_quality, right_experiment, metric)
        rows.append(
            {
                "Metric": label,
                left_label: _format_mean_std(left[0], left[1]),
                right_label: _format_mean_std(right[0], right[1]),
            }
        )
    for label, metric in RHYTHM_METRICS.items():
        left = _aggregate_value(left_rhythm, left_experiment, metric)
        right = _aggregate_value(right_rhythm, right_experiment, metric)
        rows.append(
            {
                "Metric": label,
                left_label: _format_mean_std(left[0], left[1]),
                right_label: _format_mean_std(right[0], right[1]),
            }
        )
    return rows


def _load_tstr_runs(root: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for directory in sorted(root.glob("generator_seed_*")):
        if not directory.is_dir():
            continue
        try:
            generator_seed = int(directory.name.rsplit("_", 1)[1])
        except ValueError:
            continue
        path = directory / "all_results.json"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            items = json.load(handle)
        for item in items:
            row = dict(item)
            row["generator_seed"] = generator_seed
            row["classifier_seed"] = int(item["seed"])
            results.append(row)
    if not results:
        raise FileNotFoundError(
            f"No generator_seed_*/all_results.json files found under {root}"
        )
    return results


def _verify_repeated_baselines(results: Sequence[Mapping[str, Any]]) -> None:
    baseline_modes = set(TSTR_MODES) - GENERATOR_DEPENDENT_MODES
    grouped: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in results:
        if row["mode"] in baseline_modes:
            grouped[(int(row["classifier_seed"]), str(row["mode"]))].append(row)
    for key, rows in grouped.items():
        for metric in TSTR_METRICS:
            values = np.asarray([float(row[metric]) for row in rows])
            if values.size > 1 and not np.allclose(values, values[0], atol=1e-10):
                raise ValueError(
                    f"Repeated baseline {key} differs across generator seeds for {metric}."
                )


def _tstr_table(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    _verify_repeated_baselines(results)
    generator_seeds = sorted({int(row["generator_seed"]) for row in results})
    first_generator = generator_seeds[0]
    rows: list[dict[str, Any]] = []
    for mode in TSTR_MODES:
        if mode in GENERATOR_DEPENDENT_MODES:
            units: list[dict[str, float]] = []
            for generator_seed in generator_seeds:
                subset = [
                    row
                    for row in results
                    if int(row["generator_seed"]) == generator_seed
                    and row["mode"] == mode
                ]
                if subset:
                    units.append(
                        {
                            metric: float(np.mean([float(row[metric]) for row in subset]))
                            for metric in TSTR_METRICS
                        }
                    )
            unit_label = "generator seed (classifier seeds averaged)"
        else:
            subset = [
                row
                for row in results
                if int(row["generator_seed"]) == first_generator
                and row["mode"] == mode
            ]
            units = [
                {metric: float(row[metric]) for metric in TSTR_METRICS}
                for row in subset
            ]
            unit_label = "classifier seed"
        record: dict[str, Any] = {
            "Training data": TSTR_MODE_LABELS[mode],
            "Analysis unit": unit_label,
            "n": len(units),
        }
        for metric in TSTR_METRICS:
            mean, std, _ = _finite_mean_std(unit[metric] for unit in units)
            record[metric] = _format_mean_std(mean, std)
        rows.append(record)
    return rows


def _paired_tstr_table(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    comparisons = {
        "Augmented - real": ("augmented", "real"),
        "Augmented - real oversampling": ("augmented", "real_oversampled"),
        "Low-real augmented - low real": ("low_real_augmented", "low_real"),
        "Low-real augmented - low-real oversampling": (
            "low_real_augmented",
            "low_real_oversampled",
        ),
    }
    by_key = {
        (int(row["generator_seed"]), int(row["classifier_seed"]), str(row["mode"])): row
        for row in results
    }
    generator_seeds = sorted({int(row["generator_seed"]) for row in results})
    classifier_seeds = sorted({int(row["classifier_seed"]) for row in results})
    rows: list[dict[str, Any]] = []
    for label, (treatment, control) in comparisons.items():
        record: dict[str, Any] = {"Comparison": label, "n": len(generator_seeds)}
        for metric in TSTR_METRICS:
            generator_deltas: list[float] = []
            for generator_seed in generator_seeds:
                deltas = []
                for classifier_seed in classifier_seeds:
                    treatment_row = by_key.get(
                        (generator_seed, classifier_seed, treatment)
                    )
                    control_row = by_key.get(
                        (generator_seed, classifier_seed, control)
                    )
                    if treatment_row is not None and control_row is not None:
                        deltas.append(
                            float(treatment_row[metric]) - float(control_row[metric])
                        )
                if deltas:
                    generator_deltas.append(float(np.mean(deltas)))
            mean, std, _ = _finite_mean_std(generator_deltas)
            record[f"Delta {metric}"] = _format_mean_std(mean, std)
        rows.append(record)
    return rows


def _signal_rhythm_features(
    signals: np.ndarray,
    fs: float,
    scale: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    values: dict[str, list[float]] = {
        "mean_hr": [],
        "rr_cv": [],
        "rr_lag1": [],
    }
    pooled_rr: list[np.ndarray] = []
    pooled_delta: list[np.ndarray] = []
    for signal in signals:
        ecg_mv = np.asarray(signal, dtype=np.float32) * scale
        peaks = detect_r_peaks(ecg_mv, fs)
        rhythm = rr_statistics(np.diff(peaks) / fs)
        rr = rhythm.valid_rr
        features, _ = extract_window_features(ecg_mv, fs, peaks)
        values["mean_hr"].append(float(features.mean_hr))
        values["rr_cv"].append(float(features.rr_cv))
        values["rr_lag1"].append(rhythm.lag1)
        if rr.size:
            pooled_rr.append(rr)
        if rhythm.left.size:
            pooled_delta.append(rhythm.delta)
    arrays = {name: np.asarray(items, dtype=float) for name, items in values.items()}
    rr_values = np.concatenate(pooled_rr) if pooled_rr else np.empty(0)
    delta_values = np.concatenate(pooled_delta) if pooled_delta else np.empty(0)
    return arrays, rr_values, delta_values


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_hr_rrcv(
    output_dir: Path,
    real: Mapping[str, np.ndarray],
    generated: Mapping[str, np.ndarray],
) -> None:
    real_hr = _finite(real["mean_hr"])
    real_cv = _finite(real["rr_cv"])
    generated_hr = _finite(generated["mean_hr"])
    generated_cv = _finite(generated["rr_cv"])
    hr_limits = np.percentile(np.concatenate([real_hr, generated_hr]), [0.5, 99.5])
    cv_limits = np.percentile(np.concatenate([real_cv, generated_cv]), [0.5, 99.5])
    extent = [*hr_limits, *cv_limits]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharex=True, sharey=True)
    for axis, hr, cv, title in [
        (axes[0], real_hr, real_cv, "Real AFDB"),
        (axes[1], generated_hr, generated_cv, "Generated V5.3"),
    ]:
        artist = axis.hexbin(
            hr,
            cv,
            gridsize=28,
            extent=extent,
            mincnt=1,
            bins="log",
            cmap="viridis",
        )
        axis.set_title(title)
        axis.set_xlabel("Mean heart rate (bpm)")
        axis.grid(alpha=0.15)
        fig.colorbar(artist, ax=axis, label="log10 count")
    axes[0].set_ylabel("RR coefficient of variation")
    fig.suptitle("Joint HR-RR variability coverage", fontweight="bold")
    fig.tight_layout()
    _save_figure(fig, output_dir, "figure_hr_rrcv_coverage")


def _plot_rhythm_distributions(
    output_dir: Path,
    real: Mapping[str, np.ndarray],
    generated: Mapping[str, np.ndarray],
    real_rr: np.ndarray,
    generated_rr: np.ndarray,
    real_delta: np.ndarray,
    generated_delta: np.ndarray,
) -> None:
    panels = [
        ("RR interval", "s", real_rr, generated_rr),
        ("Successive RR difference", "s", real_delta, generated_delta),
        ("RR lag-1 correlation", "", real["rr_lag1"], generated["rr_lag1"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.7))
    colors = {"Real": "#264653", "Generated": "#e76f51"}
    for axis, (title, unit, real_values, generated_values) in zip(axes, panels):
        real_values = _finite(np.asarray(real_values))
        generated_values = _finite(np.asarray(generated_values))
        combined = np.concatenate([real_values, generated_values])
        low, high = np.percentile(combined, [0.5, 99.5])
        if high <= low:
            high = low + 1.0
        bins = np.linspace(low, high, 36)
        axis.hist(
            real_values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=colors["Real"],
            label="Real",
        )
        axis.hist(
            generated_values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=colors["Generated"],
            label="Generated",
        )
        axis.set_title(title)
        axis.set_xlabel(f"Value ({unit})" if unit else "Value")
        axis.set_ylabel("Density")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("AF rhythm dynamics: real versus generated", fontweight="bold")
    fig.tight_layout()
    _save_figure(fig, output_dir, "figure_rr_delta_lag1_distributions")


def _ecg_grid(axis: plt.Axes, duration: float, y_limit: float) -> None:
    axis.set_xlim(0.0, duration)
    axis.set_ylim(-y_limit, y_limit)
    axis.set_xticks(np.arange(0.0, duration + 1e-6, 1.0))
    axis.set_xticks(np.arange(0.0, duration + 1e-6, 0.2), minor=True)
    major_y = 0.5 if y_limit >= 1.0 else 0.2
    minor_y = major_y / 5.0
    axis.set_yticks(np.arange(-y_limit, y_limit + 1e-6, major_y))
    axis.set_yticks(np.arange(-y_limit, y_limit + 1e-6, minor_y), minor=True)
    axis.grid(which="major", color="#e79a9a", linewidth=0.55, alpha=0.65)
    axis.grid(which="minor", color="#f2caca", linewidth=0.30, alpha=0.55)


def _plot_ecg_examples(
    output_dir: Path,
    real_signals: np.ndarray,
    generated_signals: np.ndarray,
    fs: float,
    scale: float,
    seed: int,
) -> None:
    del seed  # Selection is deterministic and tied to pre-declared quantiles.
    number = min(3, len(real_signals), len(generated_signals))

    def prominence_values(signals: np.ndarray) -> np.ndarray:
        values = np.full(len(signals), np.nan, dtype=float)
        for index, waveform in enumerate(signals):
            waveform_mv = np.asarray(waveform, dtype=np.float32) * scale
            peaks = detect_r_peaks(waveform_mv, fs)
            target = qrs_local_morphology_targets(waveform_mv, peaks, fs)
            if target[2] >= 1.0 and target[0] > 0.0:
                values[index] = float(target[0])
        return values

    def quantile_indices(
        values: np.ndarray,
        signals: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        quantiles = np.asarray([0.25, 0.50, 0.75], dtype=float)[:number]
        valid = np.flatnonzero(np.isfinite(values))
        if valid.size < number:
            # This fallback remains deterministic and is only used if R-peak
            # detection fails on almost every available window.
            valid = np.arange(len(values))
            ranking = np.ptp(np.asarray(signals), axis=1)
            values = np.where(np.isfinite(values), values, ranking)
        targets = np.quantile(values[valid], quantiles)
        remaining = list(valid.tolist())
        selected: list[int] = []
        for target in targets:
            index = min(remaining, key=lambda item: abs(values[item] - target))
            selected.append(index)
            remaining.remove(index)
        return np.asarray(selected, dtype=int), quantiles

    real_prominence = prominence_values(real_signals)
    generated_prominence = prominence_values(generated_signals)
    real_indices, display_quantiles = quantile_indices(
        real_prominence, real_signals
    )
    generated_indices, _ = quantile_indices(
        generated_prominence, generated_signals
    )
    selected_real = np.asarray(real_signals[real_indices]) * scale
    selected_generated = np.asarray(generated_signals[generated_indices]) * scale
    all_values = np.concatenate([selected_real.ravel(), selected_generated.ravel()])
    # Use the actual extrema of the selected traces. A percentile-based limit can
    # clip the narrow R peaks that this figure is specifically intended to show.
    y_limit = float(np.max(np.abs(all_values)) * 1.08)
    y_limit = max(0.5, math.ceil(y_limit * 2.0) / 2.0)
    duration = selected_real.shape[1] / fs
    time = np.arange(selected_real.shape[1]) / fs
    fig, axes = plt.subplots(2, number, figsize=(4.6 * number, 5.6), squeeze=False)
    for column in range(number):
        percentile = int(round(display_quantiles[column] * 100))
        axes[0, column].plot(time, selected_real[column], color="black", linewidth=0.65)
        axes[0, column].set_title(
            f"Real p{percentile}\n"
            f"QRS prominence={real_prominence[real_indices[column]]:.3f} mV"
        )
        _ecg_grid(axes[0, column], duration, y_limit)
        axes[1, column].plot(
            time, selected_generated[column], color="black", linewidth=0.65
        )
        axes[1, column].set_title(
            f"Generated p{percentile}\n"
            "QRS prominence="
            f"{generated_prominence[generated_indices[column]]:.3f} mV"
        )
        _ecg_grid(axes[1, column], duration, y_limit)
        axes[1, column].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude (mV)")
    axes[1, 0].set_ylabel("Amplitude (mV)")
    fig.suptitle(
        "QRS-prominence-stratified real and generated AF ECG windows",
        fontweight="bold",
    )
    fig.tight_layout()
    _save_figure(fig, output_dir, "figure_real_generated_ecg_examples")


def _select_pair_metrics(
    real_signals: np.ndarray,
    generated_signals: np.ndarray,
    fs: float,
    scale: float,
    selection: str = "representative",
) -> tuple[int, list[dict[str, float]]]:
    """Select a representative or explicitly best-case matched ECG pair.

    Representative selection uses the pair nearest the median joint HR/RR-CV
    mismatch within the central 50% of both QRS-prominence distributions.
    Best-case selection requires strong generated QRS prominence, matching QRS
    polarity, and small HR/RR-CV errors, then minimizes a deterministic composite
    mismatch score. Both modes exclude failed detections.
    """

    if selection not in {"representative", "best"}:
        raise ValueError(f"Unsupported ECG pair selection mode: {selection}")

    rows: list[dict[str, float]] = []
    for real_signal, generated_signal in zip(real_signals, generated_signals):
        real_mv = np.asarray(real_signal, dtype=np.float32) * scale
        generated_mv = np.asarray(generated_signal, dtype=np.float32) * scale
        real_peaks = detect_r_peaks(real_mv, fs)
        generated_peaks = detect_r_peaks(generated_mv, fs)
        real_features, _ = extract_window_features(real_mv, fs, real_peaks)
        generated_features, _ = extract_window_features(
            generated_mv, fs, generated_peaks
        )
        real_morphology = qrs_local_morphology_targets(real_mv, real_peaks, fs)
        generated_morphology = qrs_local_morphology_targets(
            generated_mv, generated_peaks, fs
        )
        rows.append(
            {
                "real_hr_bpm": float(real_features.mean_hr),
                "generated_hr_bpm": float(generated_features.mean_hr),
                "real_rr_cv": float(real_features.rr_cv),
                "generated_rr_cv": float(generated_features.rr_cv),
                "real_qrs_prominence_mv": float(real_morphology[0]),
                "generated_qrs_prominence_mv": float(generated_morphology[0]),
                "real_qrs_polarity": float(real_morphology[1]),
                "generated_qrs_polarity": float(generated_morphology[1]),
                "real_amplitude_mv": float(real_features.amplitude_mv),
                "generated_amplitude_mv": float(generated_features.amplitude_mv),
                "real_peak_count": float(len(real_peaks)),
                "generated_peak_count": float(len(generated_peaks)),
            }
        )

    if not rows:
        raise ValueError("No matched ECG pairs are available for plotting")
    real_prominence = np.asarray(
        [row["real_qrs_prominence_mv"] for row in rows], dtype=float
    )
    generated_prominence = np.asarray(
        [row["generated_qrs_prominence_mv"] for row in rows], dtype=float
    )
    real_hr = np.asarray([row["real_hr_bpm"] for row in rows], dtype=float)
    generated_hr = np.asarray(
        [row["generated_hr_bpm"] for row in rows], dtype=float
    )
    real_rr_cv = np.asarray([row["real_rr_cv"] for row in rows], dtype=float)
    generated_rr_cv = np.asarray(
        [row["generated_rr_cv"] for row in rows], dtype=float
    )
    real_amplitude = np.asarray(
        [row["real_amplitude_mv"] for row in rows], dtype=float
    )
    generated_amplitude = np.asarray(
        [row["generated_amplitude_mv"] for row in rows], dtype=float
    )
    real_polarity = np.asarray(
        [row["real_qrs_polarity"] for row in rows], dtype=float
    )
    generated_polarity = np.asarray(
        [row["generated_qrs_polarity"] for row in rows], dtype=float
    )
    real_peak_count = np.asarray(
        [row["real_peak_count"] for row in rows], dtype=float
    )
    generated_peak_count = np.asarray(
        [row["generated_peak_count"] for row in rows], dtype=float
    )

    valid = (
        np.isfinite(real_prominence)
        & np.isfinite(generated_prominence)
        & np.isfinite(real_hr)
        & np.isfinite(generated_hr)
        & np.isfinite(real_rr_cv)
        & np.isfinite(generated_rr_cv)
        & np.isfinite(real_amplitude)
        & np.isfinite(generated_amplitude)
        & (real_prominence > 0.0)
        & (generated_prominence > 0.0)
        & (real_amplitude > 0.0)
        & (generated_amplitude > 0.0)
        & (real_peak_count >= 4)
        & (generated_peak_count >= 4)
    )
    valid_indices = np.flatnonzero(valid)
    if not valid_indices.size:
        raise ValueError("R-peak detection failed for every matched ECG pair")

    hr_delta = np.abs(generated_hr - real_hr)
    rr_cv_delta = np.abs(generated_rr_cv - real_rr_cv)
    hr_scale = max(float(np.median(hr_delta[valid])), 1.0)
    rr_cv_scale = max(float(np.median(rr_cv_delta[valid])), 0.01)
    score = hr_delta / hr_scale + rr_cv_delta / rr_cv_scale
    qrs_log_ratio_error = np.abs(
        np.log(
            np.maximum(generated_prominence, 1e-8)
            / np.maximum(real_prominence, 1e-8)
        )
    )
    amplitude_log_ratio_error = np.abs(
        np.log(
            np.maximum(generated_amplitude, 1e-8)
            / np.maximum(real_amplitude, 1e-8)
        )
    )

    if selection == "representative":
        real_low, real_high = np.quantile(real_prominence[valid], [0.25, 0.75])
        generated_low, generated_high = np.quantile(
            generated_prominence[valid], [0.25, 0.75]
        )
        candidates = valid.copy()
        candidates &= (real_prominence >= real_low) & (
            real_prominence <= real_high
        )
        candidates &= (generated_prominence >= generated_low) & (
            generated_prominence <= generated_high
        )
    else:
        real_low, real_high = np.quantile(real_prominence[valid], [0.10, 0.90])
        generated_low, generated_high = np.quantile(
            generated_prominence[valid], [0.75, 0.97]
        )
        candidates = valid.copy()
        candidates &= (real_prominence >= real_low) & (
            real_prominence <= real_high
        )
        candidates &= (generated_prominence >= generated_low) & (
            generated_prominence <= generated_high
        )
        candidates &= real_polarity == generated_polarity
        candidates &= hr_delta <= 3.0
        candidates &= rr_cv_delta <= 0.03
    candidate_indices = np.flatnonzero(candidates)
    if not candidate_indices.size:
        candidate_indices = valid_indices

    if selection == "representative":
        target_score = float(np.median(score[candidate_indices]))
        selected = int(
            candidate_indices[
                np.argmin(np.abs(score[candidate_indices] - target_score))
            ]
        )
        selection_score = np.abs(score - target_score)
    else:
        def percentile_rank(values: np.ndarray) -> np.ndarray:
            candidate_values = values[candidate_indices]
            order = np.argsort(candidate_values, kind="stable")
            ranks = np.empty(len(candidate_indices), dtype=float)
            ranks[order] = np.arange(len(candidate_indices), dtype=float)
            if len(candidate_indices) > 1:
                ranks /= len(candidate_indices) - 1
            result = np.full(len(values), np.inf, dtype=float)
            result[candidate_indices] = ranks
            return result

        selection_score = (
            0.25 * percentile_rank(hr_delta)
            + 0.25 * percentile_rank(rr_cv_delta)
            + 0.25 * percentile_rank(qrs_log_ratio_error)
            + 0.20 * percentile_rank(-generated_prominence)
            + 0.05 * percentile_rank(amplitude_log_ratio_error)
        )
        selected = int(candidate_indices[np.argmin(selection_score[candidate_indices])])
    for index, row in enumerate(rows):
        row["hr_absolute_error_bpm"] = float(hr_delta[index])
        row["rr_cv_absolute_error"] = float(rr_cv_delta[index])
        row["qrs_log_ratio_error"] = float(qrs_log_ratio_error[index])
        row["amplitude_log_ratio_error"] = float(amplitude_log_ratio_error[index])
        row["control_match_score"] = float(score[index])
        row["selection_score"] = float(selection_score[index])
    return selected, rows


def _r_aligned_segment(
    signal_mv: np.ndarray,
    fs: float,
    duration_seconds: float,
    anchor_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop a segment after aligning one detected R peak to a fixed time."""

    signal_mv = np.asarray(signal_mv, dtype=np.float32)
    segment_length = min(len(signal_mv), int(round(duration_seconds * fs)))
    anchor_samples = min(
        segment_length - 1, max(0, int(round(anchor_seconds * fs)))
    )
    peaks = detect_r_peaks(signal_mv, fs)
    possible = peaks[
        (peaks >= anchor_samples)
        & (peaks + (segment_length - anchor_samples) <= len(signal_mv))
    ]
    if possible.size:
        center = len(signal_mv) / 2.0
        anchor_peak = int(possible[np.argmin(np.abs(possible - center))])
        start = anchor_peak - anchor_samples
    else:
        start = max(0, (len(signal_mv) - segment_length) // 2)
    stop = start + segment_length
    segment = signal_mv[start:stop]
    segment_peaks = peaks[(peaks >= start) & (peaks < stop)] - start
    return segment, np.asarray(segment_peaks, dtype=int)


def _plot_ecg_overlay(
    output_dir: Path,
    real_signals: np.ndarray,
    generated_signals: np.ndarray,
    real_source_indices: np.ndarray,
    generated_indices: np.ndarray,
    conditions_physical: np.ndarray | None,
    fs: float,
    scale: float,
    selection: str = "representative",
) -> None:
    """Plot a real and generated ECG in one shared axis without rescaling."""

    selected, rows = _select_pair_metrics(
        real_signals, generated_signals, fs, scale, selection
    )
    metrics = rows[selected]
    duration_seconds = min(6.0, real_signals.shape[1] / fs)
    anchor_seconds = min(1.0, duration_seconds / 4.0)
    real_segment, real_peaks = _r_aligned_segment(
        np.asarray(real_signals[selected]) * scale,
        fs,
        duration_seconds,
        anchor_seconds,
    )
    generated_segment, generated_peaks = _r_aligned_segment(
        np.asarray(generated_signals[selected]) * scale,
        fs,
        duration_seconds,
        anchor_seconds,
    )
    length = min(len(real_segment), len(generated_segment))
    real_segment = real_segment[:length]
    generated_segment = generated_segment[:length]
    real_peaks = real_peaks[real_peaks < length]
    generated_peaks = generated_peaks[generated_peaks < length]
    time = np.arange(length) / fs
    extrema = np.concatenate([real_segment, generated_segment])
    y_limit = max(0.5, float(np.max(np.abs(extrema))) * 1.08)
    y_limit = math.ceil(y_limit * 2.0) / 2.0

    fig, axis = plt.subplots(figsize=(7.2, 3.45))
    axis.plot(
        time,
        real_segment,
        color="#202124",
        linewidth=0.95,
        label="Real AFDB",
        zorder=3,
    )
    axis.plot(
        time,
        generated_segment,
        color="#D55E00",
        linestyle=(0, (4.0, 2.0)),
        linewidth=1.05,
        alpha=0.92,
        label="Generated V5.3",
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
    displayed_duration = length / fs
    _ecg_grid(axis, displayed_duration, y_limit)
    axis.set_xlabel("Aligned time (s)", fontsize=9.5)
    axis.set_ylabel("Amplitude (mV)", fontsize=9.5)
    axis.tick_params(axis="both", which="major", labelsize=8.5)
    figure_title = (
        "Best-case matched real and generated AF ECG"
        if selection == "best"
        else "Condition-matched real and generated AF ECG"
    )
    axis.set_title(
        figure_title,
        pad=8,
        fontsize=10.5,
        fontweight="bold",
    )
    axis.legend(loc="upper right", frameon=False, ncol=2, fontsize=8.0)
    annotation = (
        f"HR: {metrics['real_hr_bpm']:.1f} / "
        f"{metrics['generated_hr_bpm']:.1f} bpm   "
        f"RR-CV: {metrics['real_rr_cv']:.3f} / "
        f"{metrics['generated_rr_cv']:.3f}  (real / generated)"
    )
    axis.text(
        0.012,
        0.965,
        annotation,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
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
        f"One R peak aligned at t={anchor_seconds:.1f} s; no time warping or amplitude normalization",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.7,
        color="#616161",
        style="italic",
        zorder=10,
    )
    fig.tight_layout()
    stem = (
        "figure_real_generated_ecg_overlay_best"
        if selection == "best"
        else "figure_real_generated_ecg_overlay"
    )
    _save_figure(fig, output_dir, stem)

    selection_rule = (
        "Among condition-matched pairs with HR error <=3 bpm, RR-CV error <=0.03, "
        "matching QRS polarity, real prominence within p10-p90, and generated "
        "prominence within p75-p97: minimum weighted percentile-rank mismatch "
        "(25% HR, 25% RR-CV, 25% QRS prominence ratio, 20% generated QRS "
        "strength, 5% robust amplitude ratio)"
        if selection == "best"
        else (
            "Pair nearest the median joint HR/RR-CV mismatch among condition-matched "
            "pairs with both QRS prominences in their respective central 50%"
        )
    )
    metadata: dict[str, Any] = {
        "selection_mode": selection,
        "selection_rule": selection_rule,
        "pair_count_evaluated": int(len(rows)),
        "selected_control_score_percentile": float(
            np.mean(
                np.asarray(
                    [row["control_match_score"] for row in rows], dtype=float
                )
                <= metrics["control_match_score"]
            )
        ),
        "selected_selection_score_percentile": float(
            np.mean(
                np.asarray(
                    [row["selection_score"] for row in rows], dtype=float
                )
                <= metrics["selection_score"]
            )
        ),
        "generated_archive_index": int(generated_indices[selected]),
        "real_external_source_index": int(real_source_indices[selected]),
        "sampling_frequency_hz": float(fs),
        "amplitude_scale_mv": float(scale),
        "display_duration_seconds": float(duration_seconds),
        "r_peak_anchor_seconds": float(anchor_seconds),
        "amplitude_normalization": "none",
        "time_warping": "none; one detected R peak aligned independently per trace",
        "metrics": metrics,
    }
    if conditions_physical is not None:
        values = np.asarray(conditions_physical[selected], dtype=float).reshape(-1)
        names = ["target_hr_bpm", "target_rr_cv", "target_fwave_hz", "target_amplitude_mv", "target_noise_mv"]
        metadata["generation_conditions"] = {
            name: float(value) for name, value in zip(names, values)
        }
    (output_dir / f"{stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _box(
    axis: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    color: str,
    fontsize: float = 9.0,
) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.2,
        edgecolor="#263238",
        facecolor=color,
    )
    axis.add_patch(patch)
    axis.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
    )


def _arrow(
    axis: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    style: str = "-|>",
) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=12,
            linewidth=1.25,
            color="#37474f",
        )
    )


def _poly_arrow(
    axis: plt.Axes,
    points: Sequence[tuple[float, float]],
) -> None:
    """Draw an orthogonal routed connector with one arrow head."""
    if len(points) < 2:
        raise ValueError("An arrow path needs at least two points")
    if len(points) > 2:
        x, y = zip(*points[:-1])
        axis.plot(x, y, color="#37474f", linewidth=1.25)
    _arrow(axis, points[-2], points[-1])


def _plot_method_diagram(output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(15.2, 7.4))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    # Training-only posterior path.
    training_boundary = FancyBboxPatch(
        (0.025, 0.705),
        0.47,
        0.205,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.0,
        linestyle="--",
        edgecolor="#607d8b",
        facecolor="none",
    )
    axis.add_patch(training_boundary)
    axis.text(0.035, 0.885, "Training-only posterior path", fontsize=9, color="#546e7a")
    _box(axis, (0.045, 0.755), 0.13, 0.105, "Training ECG", "#d9edf7")
    _box(axis, (0.215, 0.745), 0.15, 0.125, "1-D encoder\nq(z | ECG, c)", "#d9edf7")
    _box(axis, (0.405, 0.785), 0.07, 0.065, "$z_{morph}$", "#fff3cd")
    _box(axis, (0.405, 0.715), 0.07, 0.065, "$z_{rhythm}$", "#fff3cd")
    _arrow(axis, (0.175, 0.807), (0.215, 0.807))
    _arrow(axis, (0.365, 0.815), (0.405, 0.818))
    _arrow(axis, (0.365, 0.790), (0.405, 0.748))

    # Inference inputs.
    _box(
        axis,
        (0.035, 0.315),
        0.16,
        0.235,
        "Conditions $c$\nHR, RR-CV, f-wave\n"
        "amplitude, noise\n\nTime $t$\nFourier embedding",
        "#e8f5e9",
        fontsize=8.3,
    )
    axis.text(
        0.035,
        0.635,
        "At inference: sample latent codes; no ECG input",
        fontsize=9,
        color="#2e7d32",
    )

    # Morphology and rhythm branches.
    _box(
        axis,
        (0.31, 0.52),
        0.19,
        0.13,
        "FiLM residual MLP\n6 x 256 hidden units",
        "#e1bee7",
    )
    _box(
        axis,
        (0.265, 0.285),
        0.24,
        0.155,
        "Beatwise innovations $\\epsilon_n$\n"
        "Hard HR/RR-CV calibration\n"
        "Random crop offset",
        "#ffe0b2",
    )
    _box(
        axis,
        (0.555, 0.29),
        0.18,
        0.145,
        "$RR_n \\rightarrow f_v(t)$\n"
        "$\\phi(t)=2\\pi\\int f_v(t)dt$\n"
        "R-anchored phase",
        "#ffccbc",
    )
    _arrow(axis, (0.440, 0.785), (0.405, 0.65))
    _poly_arrow(
        axis,
        [(0.440, 0.715), (0.520, 0.715), (0.520, 0.46), (0.480, 0.44)],
    )
    _arrow(axis, (0.195, 0.47), (0.31, 0.585))
    _arrow(axis, (0.195, 0.38), (0.265, 0.36))
    _arrow(axis, (0.505, 0.36), (0.555, 0.36))

    _box(
        axis,
        (0.56, 0.535),
        0.155,
        0.085,
        "Structured\ncomponent heads",
        "#d1c4e9",
    )
    _arrow(axis, (0.50, 0.585), (0.56, 0.585))

    # Structured signal components and final summation.
    component_x = 0.77
    component_w = 0.105
    _box(axis, (component_x, 0.67), component_w, 0.11, "Q/R/S/T\nventricular", "#c8e6c9")
    _box(axis, (component_x, 0.52), component_w, 0.10, "3-oscillator\nf-wave", "#c8e6c9")
    _box(axis, (component_x, 0.37), component_w, 0.095, "Baseline", "#c8e6c9")
    _box(axis, (component_x, 0.225), component_w, 0.095, "Noise", "#c8e6c9")
    _arrow(axis, (0.715, 0.595), (component_x, 0.725))
    _poly_arrow(
        axis,
        [(0.735, 0.36), (0.745, 0.36), (0.745, 0.725), (component_x, 0.725)],
    )
    _arrow(axis, (0.715, 0.58), (component_x, 0.57))
    _arrow(axis, (0.715, 0.565), (component_x, 0.417))
    _arrow(axis, (0.715, 0.55), (component_x, 0.272))

    _box(
        axis,
        (0.91, 0.265),
        0.075,
        0.48,
        "Sum\n\nGenerated\nAF ECG",
        "#bbdefb",
    )
    for y in [0.725, 0.57, 0.417, 0.272]:
        _arrow(axis, (component_x + component_w, y), (0.91, y))

    axis.text(
        0.025,
        0.965,
        "Beatwise Hard-Calibrated Conditional CVAE-PINN",
        fontsize=16,
        fontweight="bold",
    )
    axis.text(
        0.025,
        0.925,
        "Training uses the posterior encoder; inference samples z without an ECG input.",
        fontsize=10.5,
        color="#455a64",
    )
    _save_figure(fig, output_dir, "figure_method_architecture")


def _load_signal_samples(
    generated_path: Path,
    real_root: Path,
    real_split: str,
    maximum: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    if not generated_path.exists():
        raise FileNotFoundError(f"Missing generated archive: {generated_path}")
    archive = np.load(generated_path)
    generated_all = np.asarray(archive["signals"], dtype=np.float32)
    real_path = real_root / real_split / "signals.npy"
    if not real_path.exists():
        raise FileNotFoundError(f"Missing real signal array: {real_path}")
    real_all = np.load(real_path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    generated_count = min(maximum, len(generated_all))
    real_count = min(maximum, len(real_all))
    generated_indices = rng.choice(len(generated_all), generated_count, replace=False)
    real_indices = rng.choice(len(real_all), real_count, replace=False)
    generated = generated_all[generated_indices]
    real = np.asarray(real_all[real_indices], dtype=np.float32)
    fs = float(np.asarray(archive["fs"]).reshape(-1)[0])
    scale = float(np.asarray(archive["amplitude_scale_mv"]).reshape(-1)[0])
    return real, generated, fs, scale


def _load_matched_signal_pairs(
    generated_path: Path,
    real_root: Path,
    real_split: str,
    maximum: int,
    seed: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    float,
    float,
]:
    """Load generated ECGs and the AFDB windows that supplied their conditions."""

    index_path = generated_path.with_name("afdb_matched_conditions.indices.npy")
    if not index_path.exists():
        raise FileNotFoundError(
            "The condition-matched overlay requires the saved AFDB source indices: "
            f"{index_path}"
        )
    real_path = real_root / real_split / "signals.npy"
    if not real_path.exists():
        raise FileNotFoundError(f"Missing real signal array: {real_path}")

    with np.load(generated_path) as archive:
        generated_all = np.asarray(archive["signals"], dtype=np.float32)
        conditions_all = (
            np.asarray(archive["conditions_physical"], dtype=np.float32)
            if "conditions_physical" in archive.files
            else None
        )
        fs = float(np.asarray(archive["fs"]).reshape(-1)[0])
        scale = float(np.asarray(archive["amplitude_scale_mv"]).reshape(-1)[0])
    real_source_indices_all = np.asarray(
        np.load(index_path), dtype=np.int64
    ).reshape(-1)
    if len(real_source_indices_all) != len(generated_all):
        raise ValueError(
            "Generated ECG count and matched AFDB index count differ: "
            f"{len(generated_all)} versus {len(real_source_indices_all)}"
        )
    real_all = np.load(real_path, mmap_mode="r")
    if (
        real_source_indices_all.size
        and (
            int(real_source_indices_all.min()) < 0
            or int(real_source_indices_all.max()) >= len(real_all)
        )
    ):
        raise IndexError("Matched AFDB source indices fall outside signals.npy")

    number = min(int(maximum), len(generated_all))
    rng = np.random.default_rng(seed)
    generated_indices = np.sort(
        rng.choice(len(generated_all), number, replace=False)
    )
    real_source_indices = real_source_indices_all[generated_indices]
    generated = generated_all[generated_indices]
    real = np.asarray(real_all[real_source_indices], dtype=np.float32)
    conditions = (
        conditions_all[generated_indices] if conditions_all is not None else None
    )
    return (
        real,
        generated,
        real_source_indices,
        generated_indices,
        conditions,
        fs,
        scale,
    )


def _result_value(
    frame: pd.DataFrame,
    experiment: str,
    metric: str,
) -> float:
    return _aggregate_value(frame, experiment, metric)[0]


def _write_paper_sections(
    output: Path,
    v4_quality: pd.DataFrame,
    v4_rhythm: pd.DataFrame,
    v5_quality: pd.DataFrame,
    v5_rhythm: pd.DataFrame,
    tstr_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
) -> None:
    def q(frame: pd.DataFrame, experiment: str, metric: str) -> float:
        return _result_value(frame, experiment, metric)

    v4_lag = q(v4_rhythm, "full", RHYTHM_METRICS["RR lag-1 Wasserstein"])
    v5_lag = q(
        v5_rhythm,
        "rpeak_offset_full",
        RHYTHM_METRICS["RR lag-1 Wasserstein"],
    )
    v4_rhythm_coverage = q(
        v4_rhythm,
        "full",
        RHYTHM_METRICS["Rhythm coverage (higher is better)"],
    )
    v5_rhythm_coverage = q(
        v5_rhythm,
        "rpeak_offset_full",
        RHYTHM_METRICS["Rhythm coverage (higher is better)"],
    )

    tstr_by_name = {str(row["Training data"]): row for row in tstr_rows}
    paired_by_name = {str(row["Comparison"]): row for row in paired_rows}
    real_f1 = tstr_by_name["Real"]["macro_f1"]
    augmented_f1 = tstr_by_name["Real + synthetic AF"]["macro_f1"]
    low_real_f1 = tstr_by_name["10% real"]["macro_f1"]
    low_augmented_f1 = tstr_by_name["10% real + synthetic AF"]["macro_f1"]
    low_delta = paired_by_name["Low-real augmented - low real"]["Delta macro_f1"]

    text = rf"""# 论文方法、实验与结果章节初稿

## 暂定题目

**基于逐搏硬校准条件 CVAE-PINN 的生理可控房颤心电生成方法**

英文：**Beatwise Hard-Calibrated Conditional CVAE-PINN for Physiologically Controllable Atrial Fibrillation ECG Generation**

## 1 研究目的

本研究旨在构建一种无需真实心电信号作为推理输入、能够根据生理条件生成单导联房颤心电的模型。研究重点不是以合成数据替代真实临床数据，而是同时解决房颤生成中的三个问题：平均心率及 RR 变异程度是否可控，逐搏 RR 时间动态是否符合房颤节律，以及合成房颤数据能否在真实数据有限时提供有效的数据增强。

## 2 方法

### 2.1 数据与预处理

采用 LTAFDB 作为生成模型训练与内部验证数据，AFDB 作为外部房颤真实性评价数据，CinC2017 作为 AF/非 AF 下游分类与 TSTR 数据。所有记录先按患者或记录划分，再切分为 10 s 窗口并重采样至 250 Hz，避免同一记录的窗口跨越训练集和测试集。幅值采用固定的全局尺度转换，不对单个窗口独立 z-score 标准化。

### 2.2 条件 CVAE-PINN

模型包含训练期 ECG 编码器与条件物理生成器。编码器估计形态潜变量 $z_{{morph}}$ 和节律潜变量 $z_{{rhythm}}$ 的后验分布；推理阶段不输入目标 ECG，而是从标准正态先验采样两个潜变量。条件向量包含平均心率、RR-CV、f-wave 主频、幅值和噪声水平。时间坐标经过 Fourier 特征映射，随后由六层、隐藏维度为 256 的 FiLM 残差 MLP 进行条件调制。

### 2.3 逐搏硬校准节律模块

V5.3 首先根据 $z_{{rhythm}}$ 和条件向量生成逐搏创新量 $\epsilon_n$，再通过正值变换和迭代校准得到目标平均 RR 与 RR-CV 下的 $RR_n$。窗口起点由节律潜变量的标准正态累积分布函数映射为均匀随机偏移，避免 R 峰总是出现在固定裁剪位置。离散 RR 序列被映射为分段常数瞬时频率 $f_v(t)$，并通过

$$
\phi(t)=2\pi\int_0^t f_v(\tau)\,d\tau
$$

得到单调且以 R 峰为相位零点的心室相位。最终信号由 Q/R/S/T 心室分量、三个振荡器组成的 f-wave、低频基线漂移与条件噪声相加得到；AF 模式不显式生成 P 波。

### 2.4 损失函数与课程训练

训练目标由波形 L1、MR-STFT、KL、相位与 f-wave 物理约束、条件控制、f-wave 监督、基线平滑以及 RMSSD、pNN50、lag-1 和相邻 RR 差标准差约束构成。V4 首先学习稳定的 ECG 形态、条件控制和基础物理分解；V5.3 再从同一随机种子的 V4 权重出发，以较低学习率微调逐搏节律模块。所有正式比较使用 42、123 和 2026 三个随机种子。

### 2.5 评价指标

生成质量通过 MMD、Fréchet 特征距离、density 和 coverage 评价；条件可控性通过目标值与测量值之间的 MAE 和 Pearson 相关性评价；节律一致性通过 HR、RR-CV、SDNN、RMSSD、pNN50、样本熵、lag-1、RR 与相邻 RR 差分布评价。最近邻距离与 real-real 参照用于筛查训练样本复制风险。下游实验在 CinC2017 真实测试集上比较真实训练、合成 AF 加真实 Normal、真实加合成 AF、真实过采样及 10% 真实数据条件下的对应方案。

## 3 实验设计

### 3.1 V4 与 V5.3 比较

V4 采用连续低频节律场与硬校准；V5.3 将其替换为逐搏随机创新、R 峰锚定相位和随机裁剪偏移。两者使用相同外部 AFDB、评价样本数和三个随机种子。完整数值见 `tables/table_v4_vs_v5.md`。

### 3.2 动态损失消融

在相同 V4 初始化、训练轮数和随机种子下比较 V5.3 Full 与 No-dynamic。后者只移除 RMSSD、pNN50、lag-1 和相邻 RR 差约束，其他结构与训练协议保持不变。完整数值见 `tables/table_v5_full_vs_no_dynamic.md`。

### 3.3 TSTR 与真实数据增强

采用三个生成器种子和三个分类器种子构成交叉设计。生成相关模式先在每个生成器种子内平均三个分类器种子，再以三个生成器种子作为报告单位；不依赖生成器的真实基线只按三个分类器种子统计，避免重复计算相同基线。完整数值见 `tables/table_tstr.md` 和 `tables/table_tstr_paired_deltas.md`。

## 4 结果

### 4.1 逐搏节律建模效果

V5.3 将 RR lag-1 Wasserstein 距离由 V4 的 {v4_lag:.3f} 降低至 {v5_lag:.3f}，节律 coverage 由 {v4_rhythm_coverage:.3f} 提高至 {v5_rhythm_coverage:.3f}。结合 RR、相邻 RR 差和 lag-1 分布可见，改进不仅来自平均心率和 RR-CV 的边缘校准，还来自逐搏时间排列的改善。

### 4.2 动态损失消融

Full 模型主要改善 RMSSD、样本熵、pNN50 和 lag-1 等短期动态指标，而 No-dynamic 在 RR-CV 和 SDNN 等部分边缘统计上可能更优。这说明硬校准逐搏结构提供主要的一阶节律一致性，动态损失进一步约束高阶时间特性。因此不应表述为 Full 在所有 RR 指标上均优于消融模型。

### 4.3 下游效用

真实数据训练的 Macro-F1 为 {real_f1}，加入合成 AF 后为 {augmented_f1}。在仅使用 10% 真实数据时，Macro-F1 由 {low_real_f1} 提高至 {low_augmented_f1}，生成增强的配对增益为 {low_delta}。仅使用合成 AF 加真实 Normal 的迁移性能明显较低，说明合成 AF 不能独立替代真实 AF，但能够作为真实训练数据的补充，且少数据场景下的增益更加明显。

## 5 讨论与局限性

V5.3 的优势主要体现在显式生理控制和房颤逐搏节律动态，而不是宣称生成信号与临床 ECG 完全不可区分。10 s 窗口包含的心搏数量有限，样本熵和 lag-1 估计具有较大不确定性；R 峰检测误差会共同影响真实与生成信号；density 和 coverage 依赖所选特征表示；外部 CinC2017 上较弱的 synthetic-only 结果提示仍存在形态和数据域差异。最近邻分析仅用于复制风险筛查，不构成差分隐私保证。本研究未进行专家来源盲评，因此不对临床不可区分性作结论。

## 6 建议结论

本文提出的逐搏硬校准条件 CVAE-PINN 能够在无 ECG 推理输入的条件下生成生理参数可控的房颤 ECG。逐搏创新、R 峰锚定相位与动态正则显著改善了 RR 的短期时间结构和节律覆盖度。合成数据不能替代真实 AF 数据，但在真实数据有限时能够改善外部真实测试集上的分类表现，表明其具有辅助数据增强价值。
"""
    output.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build final AF-PINN paper tables, figures and Chinese result draft"
    )
    parser.add_argument(
        "--v4-root", type=Path, default=PROJECT_ROOT / "runs" / "paper_ablations"
    )
    parser.add_argument(
        "--v5-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "paper_v5_3_curriculum",
    )
    parser.add_argument(
        "--tstr-root", type=Path, default=PROJECT_ROOT / "runs" / "tstr_v5_3"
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "final_paper_package",
    )
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    v4_quality = _load_aggregate(args.v4_root / "summary_mean_ci95.csv")
    v4_rhythm = _load_aggregate(args.v4_root / "rhythm_summary_mean_ci95.csv")
    v5_quality = _load_aggregate(args.v5_root / "summary_mean_ci95.csv")
    v5_rhythm = _load_aggregate(args.v5_root / "rhythm_summary_mean_ci95.csv")

    v4_v5 = _comparison_table(
        v4_quality,
        v4_rhythm,
        "full",
        "V4 Full",
        v5_quality,
        v5_rhythm,
        "rpeak_offset_full",
        "V5.3 Full",
    )
    _save_table_bundle(table_dir, "table_v4_vs_v5", v4_v5)

    full_no_dynamic = _comparison_table(
        v5_quality,
        v5_rhythm,
        "rpeak_offset_no_dynamic_loss",
        "No-dynamic",
        v5_quality,
        v5_rhythm,
        "rpeak_offset_full",
        "Full",
    )
    _save_table_bundle(
        table_dir, "table_v5_full_vs_no_dynamic", full_no_dynamic
    )

    tstr_results = _load_tstr_runs(args.tstr_root)
    tstr_rows = _tstr_table(tstr_results)
    paired_rows = _paired_tstr_table(tstr_results)
    _save_table_bundle(table_dir, "table_tstr", tstr_rows)
    _save_table_bundle(table_dir, "table_tstr_paired_deltas", paired_rows)

    raw_tstr = [
        {
            "generator_seed": row["generator_seed"],
            "classifier_seed": row["classifier_seed"],
            "mode": row["mode"],
            **{metric: row[metric] for metric in TSTR_METRICS},
        }
        for row in tstr_results
    ]
    _write_csv(table_dir / "tstr_all_63_runs.csv", raw_tstr)

    real_signals, generated_signals, fs, scale = _load_signal_samples(
        args.generated.resolve(),
        args.real_root.resolve(),
        args.real_split,
        args.maximum,
        args.seed,
    )
    real_features, real_rr, real_delta = _signal_rhythm_features(
        real_signals, fs, scale
    )
    generated_features, generated_rr, generated_delta = _signal_rhythm_features(
        generated_signals, fs, scale
    )

    _plot_hr_rrcv(figure_dir, real_features, generated_features)
    _plot_rhythm_distributions(
        figure_dir,
        real_features,
        generated_features,
        real_rr,
        generated_rr,
        real_delta,
        generated_delta,
    )
    _plot_ecg_examples(
        figure_dir,
        real_signals,
        generated_signals,
        fs,
        scale,
        args.seed,
    )
    (
        matched_real,
        matched_generated,
        matched_real_indices,
        matched_generated_indices,
        matched_conditions,
        matched_fs,
        matched_scale,
    ) = _load_matched_signal_pairs(
        args.generated.resolve(),
        args.real_root.resolve(),
        args.real_split,
        args.maximum,
        args.seed,
    )
    _plot_ecg_overlay(
        figure_dir,
        matched_real,
        matched_generated,
        matched_real_indices,
        matched_generated_indices,
        matched_conditions,
        matched_fs,
        matched_scale,
    )
    _plot_method_diagram(figure_dir)

    _write_paper_sections(
        output_dir / "paper_methods_experiments_results_cn.md",
        v4_quality,
        v4_rhythm,
        v5_quality,
        v5_rhythm,
        tstr_rows,
        paired_rows,
    )

    manifest = {
        "v4_root": str(args.v4_root.resolve()),
        "v5_root": str(args.v5_root.resolve()),
        "tstr_root": str(args.tstr_root.resolve()),
        "generated": str(args.generated.resolve()),
        "real_root": str(args.real_root.resolve()),
        "real_split": args.real_split,
        "maximum": args.maximum,
        "seed": args.seed,
        "statistical_units": {
            "real_baselines": "three classifier seeds; duplicate generator copies removed",
            "generator_dependent_tstr": (
                "classifier seeds averaged within each generator seed; mean and SD over three generator seeds"
            ),
            "paired_tstr": (
                "paired within classifier seed, averaged within generator seed; mean and SD over three generator seeds"
            ),
        },
    }
    (output_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Final paper package written to: {output_dir}")


if __name__ == "__main__":
    main()
