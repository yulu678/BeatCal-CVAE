from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_records(path: Path) -> set[str]:
    records: set[str] = set()
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.add(str(json.loads(line)["record"]))
    return records


def sampled_indices(length: int, maximum: int | None) -> np.ndarray:
    if maximum is None or length <= maximum:
        return np.arange(length)
    return np.linspace(0, length - 1, maximum).round().astype(int)


def check_split(split_dir: Path, maximum: int | None) -> tuple[set[str], list[str]]:
    problems: list[str] = []
    signals = np.load(split_dir / "signals.npy", mmap_mode="r")
    labels_path = split_dir / "labels.npy"
    if labels_path.exists():
        labels = np.load(labels_path, mmap_mode="r")
        if len(signals) != len(labels):
            problems.append(f"{split_dir.name}: signals/labels length mismatch")
        arrays = {"signals": signals, "labels": labels}
    else:
        conditions = np.load(split_dir / "conditions.npy", mmap_mode="r")
        fwaves = np.load(split_dir / "fwaves.npy", mmap_mode="r")
        if not (len(signals) == len(conditions) == len(fwaves)):
            problems.append(f"{split_dir.name}: signals/conditions/fwaves length mismatch")
        if conditions.ndim != 2 or conditions.shape[1] != 5:
            problems.append(f"{split_dir.name}: conditions must have shape [N, 5]")
        arrays = {"signals": signals, "conditions": conditions, "fwaves": fwaves}

    indices = sampled_indices(len(signals), maximum)
    for name, array in arrays.items():
        sample = np.asarray(array[indices])
        if not np.all(np.isfinite(sample)):
            problems.append(f"{split_dir.name}: {name} contains NaN/Inf")
    if "conditions" in arrays:
        conditions_sample = np.asarray(arrays["conditions"][indices])
        if np.min(conditions_sample) < -1e-5 or np.max(conditions_sample) > 1.00001:
            problems.append(f"{split_dir.name}: normalized conditions are outside [0, 1]")
    print(
        f"{split_dir.name:10s} signals={tuple(signals.shape)} "
        f"range=[{float(np.min(signals[indices])):.3f}, {float(np.max(signals[indices])):.3f}]"
    )
    return read_records(split_dir / "meta.jsonl"), problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit preprocessed arrays and record-level splits")
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true", help="Scan every window instead of 512 samples")
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    split_names = list(manifest.get("splits", {}))
    if not split_names:
        split_names = [path.name for path in root.iterdir() if (path / "signals.npy").exists()]
    print(f"Dataset: {manifest.get('dataset')} root={root}")
    records: dict[str, set[str]] = {}
    problems: list[str] = []
    for split in split_names:
        records[split], split_problems = check_split(root / split, None if args.full else 512)
        problems.extend(split_problems)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = records[left] & records[right]
            if overlap:
                problems.append(f"record leakage between {left}/{right}: {sorted(overlap)[:5]}")
    if problems:
        print("\nFAILED:")
        for problem in problems:
            print(f"- {problem}")
        raise SystemExit(1)
    print("\nProcessed dataset check: PASS")


if __name__ == "__main__":
    main()
