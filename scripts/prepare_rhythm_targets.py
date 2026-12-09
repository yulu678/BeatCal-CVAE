from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from af_pinn_gen.data.signal_features import (
    RHYTHM_TARGET_NAMES,
    RHYTHM_TARGET_FILENAME,
    RHYTHM_TARGET_NAMES_FILENAME,
    RHYTHM_TARGET_VERSION,
    detect_r_peaks,
    rr_dynamic_targets,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def prepare_split(
    split_dir: Path, fs: float, scale: float, overwrite: bool,
    raw_dir: Path | None = None,
) -> None:
    output = split_dir / RHYTHM_TARGET_FILENAME
    if output.exists() and not overwrite:
        print(f"SKIP existing: {output}")
        return
    signals_path = split_dir / "signals.npy"
    if not signals_path.exists():
        return
    signals = np.load(signals_path, mmap_mode="r")
    if not len(signals):
        raise ValueError(f"No signal windows in {signals_path}")
    window_meta = None
    record_bases: dict[str, Path] = {}
    annotation_cache: dict[str, np.ndarray] = {}
    if raw_dir is not None:
        # Reuse the exact annotation selection used by AF preprocessing.
        from af_pinn_gen.data.preprocess import _qrs_samples

        window_meta = [json.loads(line) for line in (split_dir / "meta.jsonl").read_text(
            encoding="utf-8"
        ).splitlines() if line.strip()]
        if len(window_meta) != len(signals):
            raise ValueError("meta.jsonl rows must align with signals.npy")
        for header in raw_dir.rglob("*.hea"):
            if header.stem in record_bases:
                raise ValueError(f"Ambiguous record name under raw directory: {header.stem}")
            record_bases[header.stem] = header.with_suffix("")
        missing = {row["record"] for row in window_meta} - record_bases.keys()
        if missing:
            raise FileNotFoundError(f"Raw annotation records not found: {sorted(missing)}")
    rows = []
    annotation_windows = 0
    legacy_bridge_windows = 0
    for index, signal in enumerate(tqdm(signals, desc=f"rhythm targets {split_dir.name}")):
        ecg_mv = np.asarray(signal, dtype=np.float32) * scale
        peaks = np.empty(0, dtype=np.int64)
        if window_meta is not None:
            row = window_meta[index]
            record = row["record"]
            if record not in annotation_cache:
                annotation_cache[record] = _qrs_samples(record_bases[record])
            qrs = annotation_cache[record]
            start, source_fs = int(row["source_start"]), float(row["source_fs"])
            stop = start + int(round(len(signal) / fs * source_fs))
            local = qrs[(qrs >= start) & (qrs < stop)] - start
            peaks = np.rint(local * fs / source_fs).astype(np.int64)
        if peaks.size >= 2:
            annotation_windows += 1
        else:
            peaks = detect_r_peaks(ecg_mv, fs)
        target = rr_dynamic_targets(peaks, fs)
        rows.append(target)
        legacy_bridge_windows += int(target[5] < max(target[4] - 1, 0))
    np.save(output, np.stack(rows).astype(np.float32))
    np.save(split_dir / RHYTHM_TARGET_NAMES_FILENAME, np.asarray(RHYTHM_TARGET_NAMES))
    metadata = {
        "version": RHYTHM_TARGET_VERSION,
        "target_names": RHYTHM_TARGET_NAMES,
        "adjacency": "original RR positions; both intervals valid in [0.25, 2.5] seconds",
        "r_peak_source": "annotations with detector fallback" if raw_dir else "detect_r_peaks on stored signals",
        "raw_dir": str(raw_dir.resolve()) if raw_dir else None,
        "annotation_windows": annotation_windows,
        "detector_windows": len(rows) - annotation_windows,
        "windows_where_legacy_filtering_would_bridge_a_gap": legacy_bridge_windows,
        "fs": fs,
        "amplitude_scale_mv": scale,
        "num_windows": len(rows),
    }
    (split_dir / "rhythm_targets_v2.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"saved {len(rows)} rhythm targets to {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build adjacency-preserving v2 targets; leave legacy target files unchanged"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ltafdb",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument(
        "--raw-dir", type=Path,
        help="Use original WFDB annotations via meta.jsonl, with the same fallback as preprocessing",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing v2 files only")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = args.root.resolve()
    with (root / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    fs = float(manifest["target_fs"])
    scale = float(manifest.get("amplitude_scale_mv", 5.0))
    for split in args.splits:
        prepare_split(root / split, fs, scale, args.overwrite, args.raw_dir)


if __name__ == "__main__":
    main()
