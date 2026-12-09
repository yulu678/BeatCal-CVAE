from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from af_pinn_gen.data.signal_features import detect_r_peaks, rr_statistics


METRICS = ("mean_hr", "rr_cv", "sdnn_ms", "rmssd_ms", "pnn50", "rr_lag1", "num_peaks")


def _rr_metrics(rr: np.ndarray, valid_mask: np.ndarray | None = None) -> dict[str, float] | None:
    rr = np.asarray(rr, dtype=float)
    rhythm = rr_statistics(rr, valid_mask)
    rr = rhythm.valid_rr
    if not rhythm.left.size:
        return None
    return {
        "mean_hr": float(60.0 / np.mean(rr)),
        "rr_cv": float(np.std(rr) / np.mean(rr)),
        "sdnn_ms": float(np.std(rr) * 1000.0),
        "rmssd_ms": rhythm.rmssd_ms,
        "pnn50": rhythm.pnn50,
        "rr_lag1": rhythm.lag1,
        "num_peaks": float(rr.size + 1),
    }


def _mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        name: float(np.nanmean([row[name] for row in rows]))
        for name in METRICS
    }


def _signal_summary(signals: np.ndarray, fs: float, scale: float) -> dict[str, float | int]:
    rows: list[dict[str, float]] = []
    for waveform in signals:
        peaks = detect_r_peaks(np.asarray(waveform, dtype=np.float32) * scale, fs)
        metrics = _rr_metrics(np.diff(peaks) / fs)
        if metrics is not None:
            rows.append(metrics)
    return {"valid_windows": len(rows), **_mean_rows(rows)}


def _schedule_summary(
    beat_rr: np.ndarray,
    beat_mask: np.ndarray,
) -> tuple[dict[str, float | int], dict[str, float]]:
    rows: list[dict[str, float]] = []
    pooled: list[np.ndarray] = []
    for rr, mask in zip(beat_rr, beat_mask):
        active = np.asarray(rr, dtype=float)[np.asarray(mask, dtype=bool)]
        pooled.append(active)
        metrics = _rr_metrics(rr, np.asarray(mask, dtype=bool))
        if metrics is not None:
            rows.append(metrics)
    pooled_rr = np.concatenate(pooled) if pooled else np.empty(0)
    outside = {
        "fraction_below_0_25_s": float(np.mean(pooled_rr < 0.25)) if pooled_rr.size else 0.0,
        "fraction_above_2_50_s": float(np.mean(pooled_rr > 2.50)) if pooled_rr.size else 0.0,
    }
    return {"valid_windows": len(rows), **_mean_rows(rows)}, outside


def _print_row(name: str, row: dict[str, float | int]) -> None:
    print(
        f"{name:32s} valid={int(row['valid_windows']):4d} "
        f"HR={row['mean_hr']:7.2f} CV={row['rr_cv']:6.3f} "
        f"SDNN={row['sdnn_ms']:7.2f} RMSSD={row['rmssd_ms']:7.2f} "
        f"pNN50={row['pnn50']:6.3f} lag1={row['rr_lag1']:7.3f} "
        f"peaks={row['num_peaks']:6.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Locate where an internal beat schedule is altered during ECG rendering."
    )
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    archive = np.load(args.generated)
    maximum = min(int(args.maximum), len(archive["signals"]))
    fs = float(archive["fs"])
    scale = float(archive["amplitude_scale_mv"])
    ventricular = archive["ventricular"][:maximum]
    fwave = archive["fwaves"][:maximum]
    baseline = archive["baseline"][:maximum]
    noise = archive["noise"][:maximum]

    report: dict[str, object] = {
        "generated": str(args.generated.resolve()),
        "num_samples": maximum,
        "components": {},
    }

    # V5 beatwise archives expose their internal RR schedule.  V4 archives
    # predate those fields, but they are still valid inputs for component and
    # detector-based rhythm analysis used by the V4-vs-V5 paper comparison.
    has_schedule = "beat_rr" in archive.files and "beat_mask" in archive.files
    if has_schedule:
        schedule, outside = _schedule_summary(
            archive["beat_rr"][:maximum], archive["beat_mask"][:maximum]
        )
        report["internal_beat_schedule"] = schedule
        report["schedule_rr_outside_detector_range"] = outside

    if has_schedule and "beat_start_delay" in archive.files:
        delay = np.asarray(archive["beat_start_delay"][:maximum], dtype=float).reshape(-1)
        first_rr = np.asarray(archive["beat_rr"][:maximum, 0], dtype=float)
        fraction = delay / np.maximum(first_rr, 1e-8)
        report["beat_start_fraction"] = {
            "mean": float(np.mean(fraction)),
            "std": float(np.std(fraction)),
            "p01": float(np.quantile(fraction, 0.01)),
            "p50": float(np.quantile(fraction, 0.50)),
            "p99": float(np.quantile(fraction, 0.99)),
        }
    combinations = {
        "ventricular": ventricular,
        "ventricular_plus_fwave": ventricular + fwave,
        "ventricular_plus_baseline": ventricular + baseline,
        "ventricular_plus_noise": ventricular + noise,
        "ventricular_plus_fwave_plus_baseline": ventricular + fwave + baseline,
        "total_ecg": archive["signals"][:maximum],
    }
    component_report = report["components"]
    assert isinstance(component_report, dict)
    for name, signals in combinations.items():
        component_report[name] = _signal_summary(signals, fs, scale)

    if has_schedule:
        _print_row("internal beat schedule", schedule)
    else:
        print(
            "internal beat schedule unavailable "
            "(legacy archive without beat_rr/beat_mask)"
        )
    if "beat_start_fraction" in report:
        offset = report["beat_start_fraction"]
        assert isinstance(offset, dict)
        print(
            "beat start fraction: "
            f"mean={offset['mean']:.3f} std={offset['std']:.3f} "
            f"p01={offset['p01']:.3f} p50={offset['p50']:.3f} p99={offset['p99']:.3f}"
        )
    if has_schedule:
        print(
            "schedule RR outside detector range: "
            f"<0.25s={outside['fraction_below_0_25_s']:.4f} "
            f">2.50s={outside['fraction_above_2_50_s']:.4f}"
        )
    for name, row in component_report.items():
        _print_row(name.replace("_plus_", " + ").replace("_", " "), row)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print(f"saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
