from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

from af_pinn_gen.data.signal_features import (
    detect_r_peaks,
    qrs_local_morphology_targets,
)


def _summary(values: np.ndarray) -> dict[str, float | int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"n": 0}
    quantiles = np.quantile(finite, [0.01, 0.10, 0.50, 0.90, 0.99])
    return {
        "n": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "p01": float(quantiles[0]),
        "p10": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p90": float(quantiles[3]),
        "p99": float(quantiles[4]),
    }


def _extreme_span(signals: np.ndarray) -> np.ndarray:
    return np.quantile(signals, 0.995, axis=1) - np.quantile(
        signals, 0.005, axis=1
    )


def _qrs_prominence(signals: np.ndarray, fs: float) -> np.ndarray:
    """Median R-deflection prominence relative to a local ECG baseline."""
    results = np.full(len(signals), np.nan, dtype=float)
    outer = max(2, int(round(0.16 * fs)))
    inner = max(1, int(round(0.05 * fs)))
    for index, waveform in enumerate(signals):
        peaks = detect_r_peaks(waveform, fs)
        prominences: list[float] = []
        for peak in peaks:
            left = max(0, int(peak) - outer)
            right = min(waveform.size, int(peak) + outer + 1)
            baseline_values = np.concatenate(
                [
                    waveform[left : max(left, int(peak) - inner)],
                    waveform[min(right, int(peak) + inner + 1) : right],
                ]
            )
            if baseline_values.size:
                local_baseline = float(np.median(baseline_values))
                prominences.append(abs(float(waveform[peak]) - local_baseline))
        if prominences:
            results[index] = float(np.median(prominences))
    return results


def _qrs_positive_polarity(signals: np.ndarray, fs: float) -> np.ndarray:
    results = np.full(len(signals), np.nan, dtype=float)
    for index, waveform in enumerate(signals):
        peaks = detect_r_peaks(waveform, fs)
        target = qrs_local_morphology_targets(waveform, peaks, fs)
        if target[2] >= 1.0:
            results[index] = float(target[1])
    return results


def _fwave_modulation(fwaves: np.ndarray, fs: float) -> dict[str, object]:
    analytic = signal.hilbert(fwaves, axis=1)
    envelope = np.abs(analytic)
    envelope_cv = np.std(envelope, axis=1) / np.maximum(
        np.mean(envelope, axis=1), 1e-8
    )
    phase = np.unwrap(np.angle(analytic), axis=1)
    instantaneous_hz = np.diff(phase, axis=1) * fs / (2.0 * np.pi)
    instantaneous_hz = np.where(
        (instantaneous_hz >= 3.0) & (instantaneous_hz <= 12.0),
        instantaneous_hz,
        np.nan,
    )
    frequency_std = np.nanstd(instantaneous_hz, axis=1)
    return {
        "amplitude_envelope_cv": _summary(envelope_cv),
        "instantaneous_frequency_std_hz": _summary(frequency_std),
    }


def _rhythm_schedule_check(
    generated: np.lib.npyio.NpzFile,
    reference_path: Path | None,
    maximum: int,
) -> dict[str, object] | None:
    if reference_path is None:
        return None
    reference = np.load(reference_path)
    required = ("beat_rr", "beat_mask", "beat_start_delay")
    missing = [
        name
        for name in required
        if name not in generated.files or name not in reference.files
    ]
    if missing:
        return {"unchanged": False, "missing_fields": missing}
    count = min(maximum, len(generated["beat_rr"]), len(reference["beat_rr"]))
    rr_delta = np.max(
        np.abs(
            np.asarray(generated["beat_rr"][:count], dtype=float)
            - np.asarray(reference["beat_rr"][:count], dtype=float)
        )
    )
    delay_delta = np.max(
        np.abs(
            np.asarray(generated["beat_start_delay"][:count], dtype=float)
            - np.asarray(reference["beat_start_delay"][:count], dtype=float)
        )
    )
    masks_equal = bool(
        np.array_equal(
            generated["beat_mask"][:count], reference["beat_mask"][:count]
        )
    )
    return {
        "num_compared": count,
        "max_abs_beat_rr_delta_s": float(rr_delta),
        "max_abs_start_delay_delta_s": float(delay_delta),
        "beat_masks_equal": masks_equal,
        "unchanged": bool(rr_delta <= 1e-7 and delay_delta <= 1e-7 and masks_equal),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit V5.4 QRS amplitude, V/F balance and frozen rhythm"
    )
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--real-root", type=Path, required=True)
    parser.add_argument("--real-split", default="external")
    parser.add_argument("--reference-generated", type=Path, default=None)
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratio-floor", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-unchanged-rhythm", action="store_true")
    args = parser.parse_args()

    archive = np.load(args.generated)
    count = min(int(args.maximum), len(archive["signals"]))
    fs = float(np.asarray(archive["fs"]).reshape(-1)[0])
    scale = float(np.asarray(archive["amplitude_scale_mv"]).reshape(-1)[0])
    generated = np.asarray(archive["signals"][:count], dtype=float) * scale
    ventricular = np.asarray(archive["ventricular"][:count], dtype=float) * scale
    fwaves = np.asarray(archive["fwaves"][:count], dtype=float) * scale

    real_all = np.load(
        args.real_root / args.real_split / "signals.npy", mmap_mode="r"
    )
    rng = np.random.default_rng(args.seed)
    real_indices = rng.choice(
        len(real_all), min(count, len(real_all)), replace=False
    )
    real = np.asarray(real_all[real_indices], dtype=float) * scale

    # The calibration itself uses full component peak-to-peak amplitude, so the
    # audit reports the same definition rather than a quantile approximation.
    ventricular_span = np.ptp(ventricular, axis=1)
    fwave_span = np.ptp(fwaves, axis=1)
    ratio = ventricular_span / np.maximum(fwave_span, 1e-8)
    schedule_check = _rhythm_schedule_check(
        archive, args.reference_generated, count
    )
    report: dict[str, object] = {
        "generated": str(args.generated.resolve()),
        "real_root": str(args.real_root.resolve()),
        "num_generated": count,
        "num_real": len(real),
        "qrs_prominence_mv": {
            "real": _summary(_qrs_prominence(real, fs)),
            "generated": _summary(_qrs_prominence(generated, fs)),
        },
        "qrs_positive_polarity_fraction": {
            "real": float(np.nanmean(_qrs_positive_polarity(real, fs))),
            "generated": float(
                np.nanmean(_qrs_positive_polarity(generated, fs))
            ),
        },
        "extreme_p99_5_minus_p00_5_mv": {
            "real": _summary(_extreme_span(real)),
            "generated": _summary(_extreme_span(generated)),
        },
        "ventricular_to_fwave_ratio": {
            **_summary(ratio),
            "configured_floor": float(args.ratio_floor),
            "fraction_below_floor": float(np.mean(ratio < args.ratio_floor)),
        },
        "fwave_modulation": _fwave_modulation(fwaves, fs),
        "rhythm_schedule_check": schedule_check,
    }
    if "ventricular_gain" in archive.files:
        report["ventricular_gain"] = _summary(
            np.asarray(archive["ventricular_gain"][:count]).reshape(-1)
        )
    if "hard_qrs_gain" in archive.files:
        report["hard_qrs_gain"] = _summary(
            np.asarray(archive["hard_qrs_gain"][:count]).reshape(-1)
        )
    if "target_qrs_prominence_mv" in archive.files:
        report["target_qrs_prominence_mv"] = _summary(
            np.asarray(
                archive["target_qrs_prominence_mv"][:count]
            ).reshape(-1)
        )
    if "global_lead_polarity" in archive.files:
        lead_polarity = np.asarray(
            archive["global_lead_polarity"][:count], dtype=float
        ).reshape(-1)
        report["global_lead_polarity"] = {
            "positive_fraction": float(np.mean(lead_polarity > 0.0)),
            "negative_fraction": float(np.mean(lead_polarity < 0.0)),
            "is_binary": bool(np.all(np.abs(lead_polarity) == 1.0)),
        }
    if "ventricular_polarity" in archive.files:
        polarity = np.asarray(
            archive["ventricular_polarity"][:count], dtype=float
        ).reshape(-1)
        report["ventricular_polarity"] = {
            "positive_fraction": float(np.mean(polarity > 0.0)),
            "negative_fraction": float(np.mean(polarity < 0.0)),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"saved {args.output.resolve()}")

    if args.require_unchanged_rhythm:
        if not schedule_check or not bool(schedule_check.get("unchanged", False)):
            raise SystemExit("V5.4 rhythm gate FAILED")
        print("V5.4 rhythm gate PASSED: internal RR schedule is unchanged")


if __name__ == "__main__":
    main()
