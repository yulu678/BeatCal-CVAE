from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from af_pinn_gen.models import ConditionalVAEPINN
from af_pinn_gen.qrs_calibration import fit_robust_qrs_calibration


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a weight-free V5.4.1b checkpoint using only LTAFDB "
            "training QRS targets"
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_4_morphology"
            / "formal"
            / "seed_42"
            / "best.pt"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "paper_v5_4_1b_hard_qrs.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_4_1b_qrs"
            / "screen"
            / "seed_42"
            / "calibrated.pt"
        ),
    )
    args = parser.parse_args()

    source_path = args.source.resolve()
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    with args.config.open("r", encoding="utf-8") as handle:
        overlay = yaml.safe_load(handle)

    config = copy.deepcopy(source["config"])
    config["seed"] = 42
    config["experiment_name"] = str(overlay["experiment_name"])
    config["output_dir"] = str(args.output.resolve().parent)
    config.setdefault("model", {}).update(overlay.get("model", {}))
    config.setdefault("generation", {}).update(overlay.get("generation", {}))
    config["model"]["hard_qrs_calibration_scale_mv"] = float(
        config["data"]["amplitude_scale_mv"]
    )

    calibration_config = overlay["calibration"]
    data_root = Path(config["data"]["root"])
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    split = str(calibration_config.get("split", "train"))
    if split != "train":
        raise ValueError(
            "V5.4.1b calibration is pre-registered as training-only; "
            f"received split={split!r}"
        )
    split_root = data_root / split
    conditions_path = split_root / "conditions.npy"
    targets_path = split_root / str(
        calibration_config.get(
            "qrs_target_file", "qrs_morphology_targets.npy"
        )
    )
    fit = fit_robust_qrs_calibration(
        np.load(conditions_path, mmap_mode="r"),
        np.load(targets_path, mmap_mode="r"),
        config["data"]["condition_ranges"],
        num_bins=int(calibration_config.get("num_bins", 11)),
        lower_quantile=float(
            calibration_config.get("lower_quantile", 0.01)
        ),
        upper_quantile=float(
            calibration_config.get("upper_quantile", 0.99)
        ),
    )
    config["model"][
        "hard_qrs_calibration_condition_knots_mv"
    ] = list(fit.condition_knots_mv)
    config["model"][
        "hard_qrs_calibration_target_knots_mv"
    ] = list(fit.target_knots_mv)

    # The new calibration uses non-persistent buffers and no trainable head.
    # Strict loading proves that the completed V5.4 weights are unchanged.
    model = ConditionalVAEPINN(
        config["model"],
        condition_ranges=config["data"]["condition_ranges"],
    )
    model.load_state_dict(source["model"], strict=True)

    checkpoint = copy.deepcopy(source)
    checkpoint["config"] = config
    checkpoint["source_checkpoint"] = str(source_path)
    checkpoint["qrs_calibration"] = {
        **fit.as_dict(),
        "fit_database": "ltafdb",
        "fit_split": "train",
        "conditions_path": str(conditions_path.resolve()),
        "targets_path": str(targets_path.resolve()),
        "trainable_parameters_added": 0,
        "global_lead_polarity": config["generation"][
            "global_lead_polarity"
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(json.dumps(checkpoint["qrs_calibration"], indent=2))
    print(f"saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
