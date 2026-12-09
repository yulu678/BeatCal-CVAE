from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import wfdb
from tqdm import tqdm

from af_pinn_gen.data.signal_features import (
    QRS_MORPHOLOGY_TARGET_NAMES,
    detect_r_peaks,
    qrs_local_morphology_targets,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


BEAT_SYMBOLS = {
    "N", "L", "R", "A", "a", "J", "S", "V", "F", "e", "j", "E", "/", "f", "Q",
}


def _record_bases(raw_root: Path) -> dict[str, Path]:
    return {path.stem: path.with_suffix("") for path in raw_root.rglob("*.hea")}


def _annotation_samples(record_base: Path) -> np.ndarray:
    for extension in ("qrs", "atr"):
        try:
            annotation = wfdb.rdann(str(record_base), extension)
        except (FileNotFoundError, OSError):
            continue
        mask = np.asarray(
            [symbol in BEAT_SYMBOLS for symbol in annotation.symbol], dtype=bool
        )
        return np.asarray(annotation.sample, dtype=np.int64)[mask]
    return np.empty(0, dtype=np.int64)


def prepare_split(
    split_dir: Path,
    fs: float,
    scale: float,
    duration: float,
    raw_root: Path | None,
    overwrite: bool,
    require_annotations: bool,
    minimum_annotation_fraction: float,
) -> None:
    output = split_dir / "qrs_morphology_targets.npy"
    if output.exists() and not overwrite:
        print(f"SKIP existing: {output}")
        return
    signals_path = split_dir / "signals.npy"
    if not signals_path.exists():
        print(f"SKIP missing split: {signals_path}")
        return
    signals = np.load(signals_path, mmap_mode="r")
    metadata_path = split_dir / "meta.jsonl"
    metadata = None
    record_bases: dict[str, Path] = {}
    if raw_root is not None and raw_root.exists() and metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = [json.loads(line) for line in handle if line.strip()]
        if len(metadata) != len(signals):
            raise ValueError(
                f"Metadata/signal length mismatch in {split_dir}: "
                f"{len(metadata)} != {len(signals)}"
            )
        record_bases = _record_bases(raw_root)
    if require_annotations and metadata is None:
        raise FileNotFoundError(
            f"Official R-peak annotations require {metadata_path} and raw root "
            f"{raw_root}"
        )
    annotation_cache: dict[str, np.ndarray] = {}
    annotation_rows = 0
    detector_rows = 0
    rows: list[np.ndarray] = []
    for index, stored_signal in enumerate(
        tqdm(signals, desc=f"QRS targets {split_dir.name}")
    ):
        ecg_mv = np.asarray(stored_signal, dtype=np.float32) * scale
        peaks = np.empty(0, dtype=np.int64)
        if metadata is not None:
            row = metadata[index]
            record_name = str(row["record"])
            record_base = record_bases.get(record_name)
            if record_base is not None:
                if record_name not in annotation_cache:
                    annotation_cache[record_name] = _annotation_samples(
                        record_base
                    )
                source_peaks = annotation_cache[record_name]
                source_start = int(row["source_start"])
                source_fs = float(row["source_fs"])
                source_stop = source_start + int(round(duration * source_fs))
                local = source_peaks[
                    (source_peaks >= source_start)
                    & (source_peaks < source_stop)
                ] - source_start
                peaks = np.rint(local * fs / source_fs).astype(np.int64)
        if peaks.size:
            annotation_rows += 1
        else:
            peaks = detect_r_peaks(ecg_mv, fs)
            detector_rows += 1
        rows.append(qrs_local_morphology_targets(ecg_mv, peaks, fs))
    annotation_fraction = annotation_rows / max(len(rows), 1)
    print(
        f"{split_dir.name}: annotation_fraction={annotation_fraction:.6f} "
        f"detector_fallback_windows={detector_rows}"
    )
    if require_annotations and annotation_fraction < minimum_annotation_fraction:
        raise RuntimeError(
            f"Annotation coverage for {split_dir.name} is "
            f"{annotation_fraction:.6f}, below required "
            f"{minimum_annotation_fraction:.6f}"
        )
    np.save(output, np.stack(rows).astype(np.float32))
    np.save(
        split_dir / "qrs_morphology_target_names.npy",
        np.asarray(QRS_MORPHOLOGY_TARGET_NAMES),
    )
    valid = np.asarray([row[2] >= 1.0 for row in rows], dtype=bool)
    prominence = np.asarray([row[0] for row in rows], dtype=float)[valid]
    polarity = np.asarray([row[1] for row in rows], dtype=float)[valid]
    print(f"saved {len(rows)} QRS morphology targets to {output}")
    print(
        "valid_fraction=",
        float(np.mean(valid)),
        "prominence_p10_p50_p90_mv=",
        np.quantile(prominence, [0.10, 0.50, 0.90]).tolist(),
        "positive_polarity_fraction=",
        float(np.mean(polarity)),
    )
    with (split_dir / "qrs_morphology_target_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "num_windows": len(rows),
                "annotation_anchored_windows": annotation_rows,
                "detector_fallback_windows": detector_rows,
                "annotation_fraction": annotation_fraction,
                "minimum_annotation_fraction": minimum_annotation_fraction,
                "raw_root": str(raw_root.resolve()) if raw_root else None,
            },
            handle,
            indent=2,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create detector-anchored real QRS prominence and polarity targets "
            "without rewriting the existing processed ECG arrays"
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ltafdb",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "ltafdb",
    )
    parser.add_argument(
        "--require-annotations",
        action="store_true",
        help=(
            "Require high official-annotation coverage while permitting a "
            "recorded detector fallback for rare annotation gaps"
        ),
    )
    parser.add_argument(
        "--minimum-annotation-fraction",
        type=float,
        default=0.95,
        help="Minimum per-split official annotation coverage when required",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = args.root.resolve()
    with (root / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    fs = float(manifest["target_fs"])
    scale = float(manifest.get("amplitude_scale_mv", 5.0))
    duration = float(manifest["duration_seconds"])
    for split in args.splits:
        prepare_split(
            root / split,
            fs,
            scale,
            duration,
            args.raw_root.resolve() if args.raw_root else None,
            args.overwrite,
            args.require_annotations,
            min(max(float(args.minimum_annotation_fraction), 0.0), 1.0),
        )


if __name__ == "__main__":
    main()
