from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from af_pinn_gen.data.signal_features import detect_r_peaks, extract_window_features, rr_statistics
from af_pinn_gen.evaluate import density_coverage


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    "mean_hr",
    "rr_cv",
    "sdnn_ms",
    "rmssd_ms",
    "rr_sample_entropy",
    "pnn50",
    "rr_lag1",
)


def _rhythm_features(
    signals: np.ndarray,
    fs: float,
    scale: float,
    label: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, float]:
    rows: dict[str, list[float]] = {name: [] for name in METRICS}
    pooled_rr: list[np.ndarray] = []
    pooled_delta: list[np.ndarray] = []
    valid_windows = 0
    for signal in tqdm(signals, desc=f"RR analysis {label}"):
        ecg_mv = np.asarray(signal, dtype=np.float32) * scale
        peaks = detect_r_peaks(ecg_mv, fs)
        rhythm = rr_statistics(np.diff(peaks) / fs)
        rr = rhythm.valid_rr
        features, _ = extract_window_features(ecg_mv, fs, peaks)
        if rhythm.left.size:
            valid_windows += 1
            pnn50 = rhythm.pnn50
            lag1 = rhythm.lag1
            pooled_delta.append(rhythm.delta)
        else:
            pnn50, lag1 = float("nan"), float("nan")
        if rr.size:
            pooled_rr.append(rr)
        values = features.as_dict()
        rows["mean_hr"].append(float(values["mean_hr"]))
        rows["rr_cv"].append(float(values["rr_cv"]))
        rows["sdnn_ms"].append(float(values["sdnn_ms"]))
        rows["rmssd_ms"].append(rhythm.rmssd_ms if rhythm.left.size else float("nan"))
        rows["rr_sample_entropy"].append(float(values["rr_sample_entropy"]))
        rows["pnn50"].append(pnn50)
        rows["rr_lag1"].append(lag1)
    arrays = {name: np.asarray(values, dtype=float) for name, values in rows.items()}
    rr_values = np.concatenate(pooled_rr) if pooled_rr else np.empty(0)
    delta_values = np.concatenate(pooled_delta) if pooled_delta else np.empty(0)
    return arrays, rr_values, delta_values, valid_windows / max(len(signals), 1)


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _distribution_report(real: np.ndarray, generated: np.ndarray) -> dict[str, float]:
    real = _finite(real)
    generated = _finite(generated)
    if real.size == 0 or generated.size == 0:
        return {"wasserstein": float("nan"), "ks": float("nan")}
    return {
        "real_mean": float(real.mean()),
        "real_std": float(real.std()),
        "generated_mean": float(generated.mean()),
        "generated_std": float(generated.std()),
        "wasserstein": float(stats.wasserstein_distance(real, generated)),
        "ks": float(stats.ks_2samp(real, generated).statistic),
    }


def _matrix(real: dict[str, np.ndarray], generated: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    real_matrix = np.column_stack([real[name] for name in METRICS])
    generated_matrix = np.column_stack([generated[name] for name in METRICS])
    medians = np.nanmedian(np.where(np.isfinite(real_matrix), real_matrix, np.nan), axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    real_matrix = np.where(np.isfinite(real_matrix), real_matrix, medians)
    generated_matrix = np.where(np.isfinite(generated_matrix), generated_matrix, medians)
    return real_matrix, generated_matrix


def _hr_cv_bin_coverage(real: dict[str, np.ndarray], generated: dict[str, np.ndarray]) -> dict[str, Any]:
    hr_edges = np.quantile(_finite(real["mean_hr"]), [0.0, 0.25, 0.5, 0.75, 1.0])
    cv_edges = np.quantile(_finite(real["rr_cv"]), [0.0, 0.25, 0.5, 0.75, 1.0])
    hr_edges[[0, -1]] = [-np.inf, np.inf]
    cv_edges[[0, -1]] = [-np.inf, np.inf]

    def occupancy(values: dict[str, np.ndarray]) -> np.ndarray:
        hr_bin = np.clip(np.digitize(values["mean_hr"], hr_edges[1:-1]), 0, 3)
        cv_bin = np.clip(np.digitize(values["rr_cv"], cv_edges[1:-1]), 0, 3)
        counts = np.zeros((4, 4), dtype=int)
        for row, column in zip(hr_bin, cv_bin):
            counts[int(row), int(column)] += 1
        return counts

    real_counts = occupancy(real)
    generated_counts = occupancy(generated)
    occupied = real_counts > 0
    return {
        "real_counts": real_counts.tolist(),
        "generated_counts": generated_counts.tolist(),
        "occupied_bin_coverage": float(np.mean(generated_counts[occupied] > 0)),
        "minimum_generated_bin_count": int(np.min(generated_counts[occupied])),
    }


def _plot(
    output: Path,
    real: dict[str, np.ndarray],
    generated: dict[str, np.ndarray],
    real_rr: np.ndarray,
    generated_rr: np.ndarray,
    real_delta: np.ndarray,
    generated_delta: np.ndarray,
) -> None:
    panels = [
        ("RR interval (s)", real_rr, generated_rr),
        ("Successive RR difference (s)", real_delta, generated_delta),
        ("RR-CV", real["rr_cv"], generated["rr_cv"]),
        ("RMSSD (ms)", real["rmssd_ms"], generated["rmssd_ms"]),
        ("RR sample entropy", real["rr_sample_entropy"], generated["rr_sample_entropy"]),
        ("RR lag-1 correlation", real["rr_lag1"], generated["rr_lag1"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for axis, (title, real_values, generated_values) in zip(axes.flat, panels):
        real_values = _finite(real_values)
        generated_values = _finite(generated_values)
        combined = np.concatenate([real_values, generated_values])
        if combined.size:
            low, high = np.percentile(combined, [1, 99])
            if high <= low:
                high = low + 1.0
            bins = np.linspace(low, high, 31)
            axis.hist(real_values, bins=bins, density=True, alpha=0.50, label="Real")
            axis.hist(generated_values, bins=bins, density=True, alpha=0.50, label="Generated")
        axis.set_title(title)
        axis.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze RR dynamics and physiological coverage")
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--real-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "afdb")
    parser.add_argument("--real-split", default="external")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "rhythm_analysis")
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    archive = np.load(args.generated)
    all_generated = np.asarray(archive["signals"], dtype=np.float32)
    real_source = np.load(args.real_root / args.real_split / "signals.npy", mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    generated_count = min(args.maximum, len(all_generated))
    real_count = min(args.maximum, len(real_source))
    generated_indices = rng.choice(len(all_generated), generated_count, replace=False)
    real_indices = rng.choice(len(real_source), real_count, replace=False)
    generated_signals = all_generated[generated_indices]
    real_signals = np.asarray(real_source[real_indices], dtype=np.float32)
    fs = float(archive["fs"])
    scale = float(archive["amplitude_scale_mv"])

    real, real_rr, real_delta, real_valid = _rhythm_features(real_signals, fs, scale, "real")
    generated, generated_rr, generated_delta, generated_valid = _rhythm_features(
        generated_signals, fs, scale, "generated"
    )
    real_matrix, generated_matrix = _matrix(real, generated)
    scaler = StandardScaler().fit(real_matrix)
    density, coverage = density_coverage(
        scaler.transform(real_matrix), scaler.transform(generated_matrix)
    )

    distributions = {
        name: _distribution_report(real[name], generated[name]) for name in METRICS
    }
    distributions["pooled_rr"] = _distribution_report(real_rr, generated_rr)
    distributions["pooled_delta_rr"] = _distribution_report(real_delta, generated_delta)
    tail_coverage = {}
    for name in METRICS:
        values = _finite(real[name])
        generated_values = _finite(generated[name])
        low, high = np.percentile(values, [1, 99])
        tail_coverage[name] = float(
            np.mean((generated_values >= low) & (generated_values <= high))
        )

    report = {
        "num_real": int(real_count),
        "num_generated": int(generated_count),
        "valid_rr_window_fraction": {
            "real": float(real_valid),
            "generated": float(generated_valid),
        },
        "distributions": distributions,
        "standardized_rhythm_density": density,
        "standardized_rhythm_coverage": coverage,
        "hr_rrcv_quartile_coverage": _hr_cv_bin_coverage(real, generated),
        "generated_fraction_inside_real_p01_p99": tail_coverage,
        "limitations": [
            "Ten-second windows contain few beats, so sample entropy and lag correlation are noisy.",
            "Marginal RR-CV agreement does not prove correct temporal ordering of RR intervals.",
            "Coverage depends on the selected feature representation and should be reported with density.",
            "R-peak detector errors affect both real and generated rhythm metrics.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "rhythm_coverage.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=True)
    _plot(
        args.output_dir / "rhythm_distributions.png",
        real,
        generated,
        real_rr,
        generated_rr,
        real_delta,
        generated_delta,
    )
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
