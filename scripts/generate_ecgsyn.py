from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from af_pinn_gen.baselines import generate_af_ecgsyn
from af_pinn_gen.data.signal_features import (
    CONDITION_NAMES,
    DEFAULT_RANGES,
    normalize_conditions,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the non-neural AF-ECGSYN baseline")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--fs", type=float, default=250.0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--heart-rate", type=float, default=90.0)
    parser.add_argument("--rr-cv", type=float, default=0.25)
    parser.add_argument("--fwave-hz", type=float, default=6.0)
    parser.add_argument("--amplitude-mv", type=float, default=1.0)
    parser.add_argument("--noise-mv", type=float, default=0.05)
    parser.add_argument("--amplitude-scale-mv", type=float, default=5.0)
    parser.add_argument(
        "--conditions",
        type=Path,
        default=None,
        help="CSV with the five physical condition columns; overrides scalar options",
    )
    parser.add_argument(
        "--conditions-npz",
        type=Path,
        default=None,
        help=(
            "Generated archive containing conditions_physical; useful for reusing "
            "the exact CVAE-PINN condition rows without a separate CSV"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.conditions is not None and args.conditions_npz is not None:
        parser.error("Use only one of --conditions and --conditions-npz")
    if args.conditions is not None:
        frame = pd.read_csv(args.conditions)
        missing = [name for name in CONDITION_NAMES if name not in frame]
        if missing:
            raise ValueError(f"Condition CSV is missing columns: {missing}")
        physical = frame[list(CONDITION_NAMES)].to_numpy(np.float32)
        number = len(physical)
    elif args.conditions_npz is not None:
        with np.load(args.conditions_npz) as archive:
            if "conditions_physical" not in archive.files:
                raise ValueError(
                    f"{args.conditions_npz} does not contain conditions_physical"
                )
            physical = np.asarray(archive["conditions_physical"], dtype=np.float32)
        if physical.ndim != 2 or physical.shape[1] != len(CONDITION_NAMES):
            raise ValueError(
                f"Expected conditions_physical[:, {len(CONDITION_NAMES)}], "
                f"got {physical.shape}"
            )
        number = len(physical)
    else:
        number = args.num_samples
        physical = np.tile(
            np.asarray(
                [
                    args.heart_rate,
                    args.rr_cv,
                    args.fwave_hz,
                    args.amplitude_mv,
                    args.noise_mv,
                ],
                dtype=np.float32,
            ),
            (number, 1),
        )
    signals = generate_af_ecgsyn(
        number,
        args.fs,
        args.duration,
        mean_hr=physical[:, 0],
        rr_cv=physical[:, 1],
        fwave_hz=physical[:, 2],
        amplitude_mv=physical[:, 3],
        noise_mv=physical[:, 4],
        amplitude_scale_mv=args.amplitude_scale_mv,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        signals=signals,
        conditions=normalize_conditions(physical, DEFAULT_RANGES),
        conditions_physical=physical,
        condition_names=np.asarray(CONDITION_NAMES),
        fs=np.asarray(args.fs),
        amplitude_scale_mv=np.asarray(args.amplitude_scale_mv),
    )
    print(f"saved {number} condition-matched AF-ECGSYN samples to {args.output.resolve()}")


if __name__ == "__main__":
    main()
