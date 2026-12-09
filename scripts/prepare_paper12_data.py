"""Freeze auditable plotting data for the twelve-figure manuscript (no training)."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from af_pinn_gen.data.signal_features import detect_r_peaks, dominant_fwave, rr_statistics
from plot_chapter5_multimodel import VERSION, model_paths, sha256


def adjacent_pairs(rr):
    """Preserve adjacency: never join across invalid intervals or windows."""
    rhythm = rr_statistics(rr)
    return np.column_stack((rhythm.left, rhythm.right))


def phase_from_schedule(rr, delay, time):
    starts = float(delay) + np.r_[0., np.cumsum(rr[:-1])]
    index = np.searchsorted(starts[1:], time, side="right")
    index = np.clip(index, 0, len(rr) - 1)
    fraction = np.clip((time - starts[index]) / rr[index], -1., 1.)
    return starts, index + fraction, 1. / rr[index]


def cohort_arrays(signals, fs=250.):
    pairs, pnn, morphology, full_psd, atrial_psd = [], [], [], [], []
    before, after = 40, 100
    for index, ecg in enumerate(signals):
        ecg = np.asarray(ecg, dtype=np.float32)
        peaks = detect_r_peaks(ecg, fs)
        rr_all = np.diff(peaks) / fs
        pairs.append(adjacent_pairs(rr_all))
        rhythm = rr_statistics(rr_all)
        pnn.append(rhythm.pnn50 if rhythm.left.size else np.nan)
        _, residual, _, _ = dominant_fwave(ecg, peaks, fs)
        frequency, p = welch(ecg, fs=fs, nperseg=1000)
        _, a = welch(residual, fs=fs, nperseg=1000)
        norm = (frequency >= .5) & (frequency <= 45.)
        anorm = (frequency >= 3.) & (frequency <= 12.)
        full_psd.append(p / max(np.trapezoid(p[norm], frequency[norm]), 1e-20))
        atrial_psd.append(a / max(np.trapezoid(a[anorm], frequency[anorm]), 1e-20))
        beats = []
        for peak in peaks:
            if peak < before or peak + after >= len(ecg):
                continue
            beat = ecg[peak-before:peak+after+1].astype(float)
            baseline = np.median(np.r_[beat[:15], beat[-15:]])
            beat -= baseline
            deflection = beat[before]
            if abs(deflection) > 1e-5:
                beats.append(beat / deflection)
        if beats:
            morphology.append(np.median(beats, axis=0))
        if (index + 1) % 500 == 0:
            print(f"  {index + 1}/{len(signals)}", flush=True)
    return {
        "pairs": np.concatenate(pairs), "pnn50": np.asarray(pnn),
        "full_psd": np.percentile(full_psd, [25, 50, 75], axis=0),
        "atrial_psd": np.percentile(atrial_psd, [25, 50, 75], axis=0),
        "morphology": np.percentile(morphology, [10, 50, 90], axis=0),
        "morphology_n": np.asarray(len(morphology)), "frequency": frequency,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.project_root.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    old = root / "manuscript/latex_chapters_1_5_multimodel_cn"
    imported = root / "paper_material_import/chapter5_external_seed42"
    paths = model_paths(root, imported, 42)
    sources, packed = {}, {}
    for name in ("real", *paths):
        cache_metadata = old / f"feature_cache/{name}.json"
        if not cache_metadata.exists() or json.loads(cache_metadata.read_text())["version"] != VERSION:
            raise ValueError(f"Rebuild adjacency-preserving v{VERSION} feature cache: {name}")
        with np.load(old / f"feature_cache/{name}.npz", allow_pickle=False) as archive:
            for key in archive.files:
                packed[f"{name}__{key}"] = archive[key]
    valid = packed["real__valid"].astype(bool)
    values = np.column_stack((packed["real__hr"], packed["real__cv"]))
    center = np.median(values[valid], axis=0)
    spread = np.percentile(values[valid], 75, axis=0) - np.percentile(values[valid], 25, axis=0)
    distance = np.sum(((values - center) / np.maximum(spread, 1e-8)) ** 2, axis=1)
    distance[~valid] = np.inf
    example_index = int(np.argmin(distance))
    packed["example_index"] = np.asarray(example_index)
    indices_path = paths["ours"].with_name("afdb_matched_conditions.indices.npy")
    indices = np.load(indices_path, allow_pickle=False)
    sources["reference_indices"] = {"path": str(indices_path), "sha256": sha256(indices_path)}
    real_path = root / "data/processed/afdb/external/signals.npy"
    real_signals = np.load(real_path, mmap_mode="r")[indices] * 5.
    for name in ("real", *paths):
        path = real_path if name == "real" else paths[name]
        print(f"Preparing {name}", flush=True)
        if name == "real":
            signals = real_signals
        else:
            with np.load(path, allow_pickle=False) as archive:
                assert float(archive["fs"]) == 250.
                signals = archive["signals"] * float(archive["amplitude_scale_mv"])
                if name == "ours":
                    for key in ("ventricular", "fwaves", "baseline", "noise", "beat_rr", "beat_mask", "beat_start_delay", "instantaneous_frequency"):
                        packed["example__" + key] = archive[key][example_index]
        if signals.shape != (2000, 2500) or not np.all(np.isfinite(signals)):
            raise ValueError(f"Unexpected signal array for {name}")
        packed[f"{name}__example"] = signals[example_index]
        for key, value in cohort_arrays(signals).items():
            packed[f"{name}__{key}"] = value
        sources[name] = {"path": str(path), "sha256": sha256(path), "windows": len(signals)}
    total = sum(packed["example__" + k] for k in ("ventricular", "fwaves", "baseline", "noise")) * 5.
    np.testing.assert_allclose(total, packed["ours__example"], atol=2e-6, rtol=1e-5)
    time = np.arange(2500) / 250.
    starts, cycles, frequency = phase_from_schedule(packed["example__beat_rr"], packed["example__beat_start_delay"].item(), time)
    np.testing.assert_allclose(frequency, packed["example__instantaneous_frequency"], atol=2e-5, rtol=1e-5)
    packed["example__starts"], packed["example__cycles"] = starts, cycles
    source_csv = root / "runs/submission_package/tables/tstr_all_63_runs.csv"
    with source_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    seeds = (42, 123, 2026)
    modes = ("real", "augmented", "real_oversampled", "low_real", "low_real_augmented", "low_real_oversampled")
    for mode in modes:
        for metric in ("macro_f1", "auroc"):
            array = np.empty((3, 3))
            for g, generator_seed in enumerate(seeds):
                for c, classifier_seed in enumerate(seeds):
                    matches = [r for r in rows if int(r["generator_seed"]) == generator_seed and int(r["classifier_seed"]) == classifier_seed and r["mode"] == mode]
                    if len(matches) != 1:
                        raise ValueError("Missing or duplicate classification run")
                    array[g, c] = float(matches[0][metric])
            packed[f"tstr__{mode}__{metric}"] = array
    sources["classification"] = {"path": str(source_csv), "sha256": sha256(source_csv), "rows": len(rows)}
    np.savez_compressed(output / "plot_data.npz", **packed)
    report = {"seed": 42, "sample_count_per_model": 2000, "fs": 250., "amplitude_scale_mv": 5.,
              "representative_archive_index": example_index, "real_reference_index": int(indices[example_index]),
              "example_selection": "Nearest real HR/RR-CV vector to real coordinate-wise median, scaled by real IQR; same archive index for all models; unconditional rows are unpaired examples.",
              "morphology": "Per-beat baseline subtraction and signed R normalization; median within each window, then 10/50/90 percentiles across valid windows.",
              "spectrum": "Welch fs=250, nperseg=1000; per-window area normalization over 0.5-45 Hz or QRS-suppressed 3-12 Hz; 25/50/75 percentiles.",
              "poincare": "Within-window consecutive pairs with both RR in [0.25,2.5] s; no cross-window joins.",
              "sources": sources, "plot_data_sha256": sha256(output / "plot_data.npz")}
    (output / "provenance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Ready: index {example_index}; {output}", flush=True)


if __name__ == "__main__":
    main()
