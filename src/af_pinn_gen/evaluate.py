from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, stats
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .data.signal_features import CONDITION_NAMES, extract_window_features


FEATURE_NAMES = (
    "mean_hr",
    "rr_cv",
    "fwave_hz",
    "amplitude_mv",
    "noise_mv",
    "sdnn_ms",
    "rmssd_ms",
    "rr_sample_entropy",
    "fwave_power",
    "fwave_spectral_entropy",
)


def _feature_matrix(signals: np.ndarray, fs: float, amplitude_scale: float) -> np.ndarray:
    rows = []
    for ecg in tqdm(signals, desc="extracting physiological features", leave=False):
        features, _ = extract_window_features(ecg * amplitude_scale, fs)
        row = features.as_dict()
        rows.append([float(row[name]) for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)


def _squared_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(
        np.sum(x * x, axis=1, keepdims=True)
        + np.sum(y * y, axis=1, keepdims=True).T
        - 2.0 * x @ y.T,
        0.0,
    )


def mmd_rbf(x: np.ndarray, y: np.ndarray, maximum: int = 2000) -> float:
    rng = np.random.default_rng(0)
    if len(x) > maximum:
        x = x[rng.choice(len(x), maximum, replace=False)]
    if len(y) > maximum:
        y = y[rng.choice(len(y), maximum, replace=False)]
    both = np.concatenate([x, y])
    distances = _squared_distances(both, both)
    nonzero = distances[distances > 0]
    bandwidth = float(np.median(nonzero)) if nonzero.size else 1.0
    bandwidth = max(bandwidth, 1e-8)
    k_xx = np.exp(-_squared_distances(x, x) / bandwidth)
    k_yy = np.exp(-_squared_distances(y, y) / bandwidth)
    k_xy = np.exp(-_squared_distances(x, y) / bandwidth)
    return float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())


def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    covariance_x = np.cov(x, rowvar=False) + np.eye(x.shape[1]) * 1e-6
    covariance_y = np.cov(y, rowvar=False) + np.eye(y.shape[1]) * 1e-6
    covariance_mean = linalg.sqrtm(covariance_x @ covariance_y)
    if np.iscomplexobj(covariance_mean):
        covariance_mean = covariance_mean.real
    return float(
        np.sum((mean_x - mean_y) ** 2)
        + np.trace(covariance_x + covariance_y - 2.0 * covariance_mean)
    )


def density_coverage(real: np.ndarray, generated: np.ndarray, k: int = 5) -> tuple[float, float]:
    k = min(k, len(real) - 1)
    if k < 1:
        return float("nan"), float("nan")
    real_distances = _squared_distances(real, real)
    radii = np.partition(real_distances, kth=k, axis=1)[:, k]
    cross = _squared_distances(real, generated)
    density = float(np.mean(np.sum(cross <= radii[:, None], axis=0) / k))
    coverage = float(np.mean(np.min(cross, axis=1) <= radii))
    return density, coverage


def privacy_nearest_neighbor_distances(
    reference_signals: np.ndarray,
    query_signals: np.ndarray,
) -> np.ndarray:
    # A fixed low-dimensional representation makes this feasible and prevents amplitude domination.
    indices = np.linspace(0, reference_signals.shape[1] - 1, 250).round().astype(int)
    reference = reference_signals[:, indices]
    query = query_signals[:, indices]
    scaler = StandardScaler().fit(reference)
    reference, query = scaler.transform(reference), scaler.transform(query)
    model = NearestNeighbors(n_neighbors=1).fit(reference)
    distances, _ = model.kneighbors(query)
    return np.asarray(distances[:, 0], dtype=np.float64)


def _distance_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "minimum": float(np.min(values)),
        "p01": float(np.percentile(values, 1)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
    }


def privacy_nearest_neighbor(
    reference_signals: np.ndarray,
    query_signals: np.ndarray,
) -> dict[str, float]:
    return _distance_summary(
        privacy_nearest_neighbor_distances(reference_signals, query_signals)
    )


def controllability(targets: np.ndarray, measured: np.ndarray) -> dict[str, dict[str, float]]:
    target_indices = {name: index for index, name in enumerate(CONDITION_NAMES)}
    measured_indices = {name: index for index, name in enumerate(FEATURE_NAMES)}
    report = {}
    for name in ("mean_hr", "rr_cv", "fwave_hz", "amplitude_mv", "noise_mv"):
        target = targets[:, target_indices[name]]
        actual = measured[:, measured_indices[name]]
        correlation = float(stats.pearsonr(target, actual).statistic) if np.std(target) > 0 and np.std(actual) > 0 else float("nan")
        report[name] = {
            "mae": float(np.mean(np.abs(target - actual))),
            "pearson_r": correlation,
        }
    return report


def _sample_rows(array: np.ndarray, maximum: int, rng: np.random.Generator) -> np.ndarray:
    if len(array) <= maximum:
        return np.asarray(array, dtype=np.float32)
    indices = rng.choice(len(array), maximum, replace=False)
    return np.asarray(array[indices], dtype=np.float32)


def evaluate(
    generated_path: Path,
    real_root: Path,
    split: str,
    output_path: Path,
    maximum: int,
    train_root: Path | None,
    train_split: str,
    privacy_real_root: Path | None,
    privacy_real_split: str,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    generated_archive = np.load(generated_path)
    all_generated = np.asarray(generated_archive["signals"], dtype=np.float32)
    if len(all_generated) > maximum:
        generated_indices = rng.choice(len(all_generated), maximum, replace=False)
    else:
        generated_indices = np.arange(len(all_generated))
    generated = all_generated[generated_indices]
    real = _sample_rows(
        np.load(real_root / split / "signals.npy", mmap_mode="r"), maximum, rng
    )
    fs = float(generated_archive["fs"])
    amplitude_scale = float(generated_archive["amplitude_scale_mv"])
    real_features = _feature_matrix(real, fs, amplitude_scale)
    generated_features = _feature_matrix(generated, fs, amplitude_scale)
    scaler = StandardScaler().fit(real_features)
    real_standard = scaler.transform(real_features)
    generated_standard = scaler.transform(generated_features)
    density, coverage = density_coverage(real_standard, generated_standard)
    report: dict[str, Any] = {
        "num_real": len(real),
        "num_generated": len(generated),
        "mmd_rbf_features": mmd_rbf(real_standard, generated_standard),
        "frechet_features": frechet_distance(real_standard, generated_standard),
        "density": density,
        "coverage": coverage,
        "wasserstein": {
            name: float(stats.wasserstein_distance(real_features[:, index], generated_features[:, index]))
            for index, name in enumerate(FEATURE_NAMES)
        },
    }
    if train_root is not None:
        training_signals = _sample_rows(
            np.load(train_root / train_split / "signals.npy", mmap_mode="r"), maximum, rng
        )
        generated_distances = privacy_nearest_neighbor_distances(training_signals, generated)
        report["privacy_nearest_neighbor"] = _distance_summary(generated_distances)
        report["privacy_reference"] = f"{train_root}:{train_split}"
        if privacy_real_root is not None:
            holdout_signals = _sample_rows(
                np.load(
                    privacy_real_root / privacy_real_split / "signals.npy",
                    mmap_mode="r",
                ),
                maximum,
                rng,
            )
            real_distances = privacy_nearest_neighbor_distances(
                training_signals, holdout_signals
            )
            real_summary = _distance_summary(real_distances)
            report["privacy_real_to_train_nearest_neighbor"] = real_summary
            real_p01 = max(real_summary["p01"], 1e-8)
            report["privacy_comparison"] = {
                "generated_to_real_median_ratio": float(
                    np.median(generated_distances)
                    / max(np.median(real_distances), 1e-8)
                ),
                "generated_fraction_below_real_p01": float(
                    np.mean(generated_distances < real_p01)
                ),
                "interpretation": (
                    "Ratios near 1 indicate real-like proximity; a large fraction below "
                    "the real p01 can indicate memorization and requires sample review."
                ),
            }
    if "conditions_physical" in generated_archive:
        report["controllability"] = controllability(
            np.asarray(generated_archive["conditions_physical"])[generated_indices],
            generated_features,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=True)
    print(json.dumps(report, indent=2, allow_nan=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate generated AF against held-out real AF")
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--real-root", required=True, type=Path)
    parser.add_argument("--split", default="external")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--train-root", type=Path, default=None, help="LTAFDB root for copy checks")
    parser.add_argument("--train-split", default="train")
    parser.add_argument(
        "--privacy-real-root",
        type=Path,
        default=None,
        help="Held-out real dataset used as a real-to-train nearest-neighbor baseline",
    )
    parser.add_argument("--privacy-real-split", default="test")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluate(
        args.generated.resolve(),
        args.real_root.resolve(),
        args.split,
        args.output.resolve(),
        args.maximum,
        args.train_root.resolve() if args.train_root else None,
        args.train_split,
        args.privacy_real_root.resolve() if args.privacy_real_root else None,
        args.privacy_real_split,
        args.seed,
    )


if __name__ == "__main__":
    main()
