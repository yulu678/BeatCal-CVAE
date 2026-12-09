from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import wfdb
import yaml
from scipy import io as scipy_io
from scipy import signal
from tqdm import tqdm

from .signal_features import (
    RHYTHM_TARGET_NAMES,
    RHYTHM_TARGET_FILENAME,
    RHYTHM_TARGET_NAMES_FILENAME,
    RHYTHM_TARGET_VERSION,
    bandpass,
    detect_r_peaks,
    extract_window_features,
    normalize_conditions,
    rr_dynamic_targets,
)


def _load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _resample_exact(x: np.ndarray, source_fs: float, target_fs: float, target_length: int) -> np.ndarray:
    ratio = Fraction(float(target_fs) / float(source_fs)).limit_denominator(1000)
    y = signal.resample_poly(x, ratio.numerator, ratio.denominator)
    if y.size < target_length:
        y = np.pad(y, (0, target_length - y.size), mode="edge")
    return np.asarray(y[:target_length], dtype=np.float32)


def _rhythm_intervals(record_base: Path, signal_length: int) -> list[tuple[int, int]]:
    annotation = wfdb.rdann(str(record_base), "atr")
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for sample, raw_note in zip(annotation.sample, annotation.aux_note):
        note = (raw_note or "").strip().upper()
        if not note.startswith("("):
            continue
        # Keep AF-only windows. Atrial flutter is a separate rhythm and is not
        # silently merged into the target distribution.
        is_af = "AFIB" in note or note == "(AF"
        if is_af and start is None:
            start = int(sample)
        elif not is_af and start is not None:
            if int(sample) > start:
                intervals.append((start, int(sample)))
            start = None
    if start is not None and signal_length > start:
        intervals.append((start, signal_length))
    return intervals


def _qrs_samples(record_base: Path) -> np.ndarray:
    for extension in ("qrs", "atr"):
        try:
            annotation = wfdb.rdann(str(record_base), extension)
        except (FileNotFoundError, OSError):
            continue
        beat_symbols = {
            "N", "L", "R", "A", "a", "J", "S", "V", "F", "e", "j", "E", "/", "f", "Q",
        }
        mask = np.asarray([symbol in beat_symbols for symbol in annotation.symbol], dtype=bool)
        return np.asarray(annotation.sample, dtype=np.int64)[mask]
    return np.empty(0, dtype=np.int64)


def _record_bases(raw_dir: Path) -> list[Path]:
    records: list[Path] = []
    for header in sorted(raw_dir.rglob("*.hea")):
        record_base = header.with_suffix("")
        signal_file = record_base.with_suffix(".dat")
        if not signal_file.exists() or signal_file.stat().st_size == 0:
            print(f"skipping annotation-only record without ECG signal: {record_base.name}")
            continue
        records.append(record_base)
    return records


def _split_records(records: list[Path], ratios: list[float], seed: int) -> dict[str, list[Path]]:
    rng = np.random.default_rng(seed)
    order = np.arange(len(records))
    rng.shuffle(order)
    records = [records[index] for index in order]
    n_train = int(round(len(records) * ratios[0]))
    n_val = int(round(len(records) * ratios[1]))
    n_train = min(n_train, len(records))
    n_val = min(n_val, len(records) - n_train)
    return {
        "train": records[:n_train],
        "val": records[n_train : n_train + n_val],
        "test": records[n_train + n_val :],
    }


def _evenly_limit(starts: list[int], maximum: int | None) -> list[int]:
    if maximum is None or len(starts) <= maximum:
        return starts
    indices = np.linspace(0, len(starts) - 1, maximum).round().astype(int)
    return [starts[index] for index in indices]


def _save_af_split(
    records: Iterable[Path],
    split_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    target_fs = float(config["target_fs"])
    duration = float(config["duration_seconds"])
    stride = float(config["stride_seconds"])
    lead = int(config.get("lead", 0))
    scale = float(config["amplitude_scale_mv"])
    target_length = int(round(target_fs * duration))
    signals: list[np.ndarray] = []
    fwaves: list[np.ndarray] = []
    conditions: list[np.ndarray] = []
    rhythm_targets: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []

    for record_base in tqdm(list(records), desc=f"preparing {split_dir.name}"):
        record = wfdb.rdrecord(str(record_base), physical=True)
        source_fs = float(record.fs)
        channel = min(lead, record.p_signal.shape[1] - 1)
        raw_signal = np.asarray(record.p_signal[:, channel], dtype=np.float32)
        intervals = _rhythm_intervals(record_base, raw_signal.size)
        qrs = _qrs_samples(record_base)
        source_window = int(round(duration * source_fs))
        source_stride = max(1, int(round(stride * source_fs)))
        starts: list[int] = []
        for begin, end in intervals:
            starts.extend(range(begin, end - source_window + 1, source_stride))
        starts = _evenly_limit(starts, config.get("max_windows_per_record"))

        for start in starts:
            stop = start + source_window
            window_mv = _resample_exact(raw_signal[start:stop], source_fs, target_fs, target_length)
            window_mv = bandpass(
                window_mv,
                target_fs,
                float(config["bandpass_hz"][0]),
                float(config["bandpass_hz"][1]),
            )
            local_qrs = qrs[(qrs >= start) & (qrs < stop)] - start
            local_qrs = np.rint(local_qrs * target_fs / source_fs).astype(np.int64)
            features, fwave_mv = extract_window_features(
                window_mv,
                target_fs,
                local_qrs if local_qrs.size >= 2 else None,
            )
            conditions.append(
                normalize_conditions(features.conditions(), config.get("condition_ranges"))
            )
            rhythm_peaks = (
                local_qrs
                if local_qrs.size >= 2
                else detect_r_peaks(window_mv, target_fs)
            )
            rhythm_targets.append(rr_dynamic_targets(rhythm_peaks, target_fs))
            signals.append(np.clip(window_mv / scale, -3.0, 3.0).astype(np.float32))
            fwaves.append(np.clip(fwave_mv / scale, -3.0, 3.0).astype(np.float32))
            metadata.append(
                {
                    "record": record_base.name,
                    "source_start": int(start),
                    "source_fs": source_fs,
                    **features.as_dict(),
                }
            )

    if not signals:
        raise RuntimeError(f"No AF windows found for {split_dir}. Check rhythm annotations and paths.")
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "signals.npy", np.stack(signals).astype(np.float32))
    np.save(split_dir / "fwaves.npy", np.stack(fwaves).astype(np.float32))
    np.save(split_dir / "conditions.npy", np.stack(conditions).astype(np.float32))
    np.save(split_dir / RHYTHM_TARGET_FILENAME, np.stack(rhythm_targets).astype(np.float32))
    np.save(split_dir / RHYTHM_TARGET_NAMES_FILENAME, np.asarray(RHYTHM_TARGET_NAMES))
    with (split_dir / "meta.jsonl").open("w", encoding="utf-8") as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "num_windows": len(signals),
        "records": sorted({row["record"] for row in metadata}),
    }


def prepare_physionet_af(
    dataset: str,
    raw_dir: Path,
    output_dir: Path,
    config: dict[str, Any],
) -> None:
    records = _record_bases(raw_dir)
    if not records:
        raise FileNotFoundError(f"No WFDB headers found under {raw_dir}")
    if dataset == "ltafdb":
        splits = _split_records(records, list(config["split"]), int(config["seed"]))
    else:
        splits = {"external": records}
    record_limit = config.get("max_records_per_split")
    if record_limit is not None:
        splits = {
            name: split_records[: int(record_limit)]
            for name, split_records in splits.items()
        }
    manifest: dict[str, Any] = {
        "dataset": dataset,
        "target_fs": float(config["target_fs"]),
        "duration_seconds": float(config["duration_seconds"]),
        "amplitude_scale_mv": float(config["amplitude_scale_mv"]),
        "condition_ranges": config["condition_ranges"],
        "rhythm_target_version": RHYTHM_TARGET_VERSION,
        "splits": {},
    }
    for name, split_records in splits.items():
        manifest["splits"][name] = _save_af_split(split_records, output_dir / name, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)


def _cinc_reference(raw_dir: Path) -> pd.DataFrame:
    candidates = list(raw_dir.rglob("REFERENCE-v3.csv")) + list(raw_dir.rglob("REFERENCE.csv"))
    if not candidates:
        raise FileNotFoundError("CinC 2017 label file REFERENCE-v3.csv was not found")
    frame = pd.read_csv(candidates[0], header=None, names=["record", "label"])
    return frame[frame["label"].isin(["A", "N"])].reset_index(drop=True)


def _save_cinc_split(
    rows: pd.DataFrame,
    mat_files: dict[str, Path],
    output_dir: Path,
    config: dict[str, Any],
) -> None:
    target_fs = float(config["target_fs"])
    duration = float(config["duration_seconds"])
    target_length = int(round(target_fs * duration))
    source_fs = 300.0
    scale = float(config["amplitude_scale_mv"])
    signals: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[dict[str, Any]] = []
    for row in tqdm(rows.itertuples(index=False), total=len(rows), desc=f"preparing {output_dir.name}"):
        mat_path = mat_files.get(row.record)
        if mat_path is None:
            continue
        mat = scipy_io.loadmat(mat_path)
        key = "val" if "val" in mat else next(key for key in mat if not key.startswith("__"))
        raw = np.asarray(mat[key]).squeeze().astype(np.float32) / 1000.0
        source_window = int(round(duration * source_fs))
        if raw.size < source_window:
            raw = np.pad(raw, (0, source_window - raw.size), mode="edge")
        available_windows = max(1, raw.size // source_window)
        requested_windows = config.get("max_windows_per_record", 5)
        max_windows = min(available_windows, int(requested_windows or available_windows))
        starts = np.linspace(0, max(0, raw.size - source_window), max_windows).round().astype(int)
        for start in np.unique(starts):
            window = _resample_exact(raw[start : start + source_window], source_fs, target_fs, target_length)
            window = bandpass(window, target_fs, 0.5, 45.0)
            signals.append(np.clip(window / scale, -3.0, 3.0).astype(np.float32))
            labels.append(1 if row.label == "A" else 0)
            metadata.append({"record": row.record, "label": row.label, "source_start": int(start)})
    if not signals:
        raise RuntimeError(f"No CinC 2017 windows found for {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "signals.npy", np.stack(signals).astype(np.float32))
    np.save(output_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
    with (output_dir / "meta.jsonl").open("w", encoding="utf-8") as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_cinc2017(raw_dir: Path, output_dir: Path, config: dict[str, Any]) -> None:
    frame = _cinc_reference(raw_dir)
    rng = np.random.default_rng(int(config["seed"]))
    train_records: set[str] = set()
    for label in ("A", "N"):
        records = frame.loc[frame["label"] == label, "record"].to_numpy(copy=True)
        rng.shuffle(records)
        cut = int(round(0.70 * len(records)))
        train_records.update(records[:cut].tolist())
    train = frame[frame["record"].isin(train_records)]
    test = frame[~frame["record"].isin(train_records)]
    record_limit = config.get("max_records_per_split")
    if record_limit is not None:
        train = train.iloc[: int(record_limit)]
        test = test.iloc[: int(record_limit)]
    mat_files = {path.stem: path for path in raw_dir.rglob("*.mat")}
    _save_cinc_split(train, mat_files, output_dir / "train", config)
    _save_cinc_split(test, mat_files, output_dir / "test", config)
    manifest = {
        "dataset": "cinc2017",
        "target_fs": float(config["target_fs"]),
        "duration_seconds": float(config["duration_seconds"]),
        "label_map": {"N": 0, "A": 1},
        "record_level_split": True,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare record-level AF-PINN datasets")
    parser.add_argument("--dataset", required=True, choices=["ltafdb", "afdb", "cinc2017"])
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", default="configs/preprocess.yaml", type=Path)
    parser.add_argument("--max-records-per-split", type=int, default=None)
    parser.add_argument("--max-windows-per-record", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = _load_config(args.config)
    if args.max_records_per_split is not None:
        config["max_records_per_split"] = args.max_records_per_split
    if args.max_windows_per_record is not None:
        config["max_windows_per_record"] = args.max_windows_per_record
    if args.dataset == "cinc2017":
        prepare_cinc2017(args.raw.resolve(), args.output.resolve(), config)
    else:
        prepare_physionet_af(args.dataset, args.raw.resolve(), args.output.resolve(), config)


if __name__ == "__main__":
    main()
