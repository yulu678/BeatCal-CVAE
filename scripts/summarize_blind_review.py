from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


SCORE_COLUMNS = (
    "af_likeness_1_to_5",
    "physiological_plausibility_1_to_5",
    "artifact_1_to_5",
)


def _icc2(frame: pd.DataFrame, value: str) -> float:
    matrix = frame.pivot_table(index="code", columns="reviewer_id", values=value, aggfunc="mean")
    matrix = matrix.dropna(axis=0, how="any")
    values = matrix.to_numpy(dtype=float)
    n, k = values.shape if values.ndim == 2 else (0, 0)
    if n < 2 or k < 2:
        return float("nan")
    grand = values.mean()
    row_means = values.mean(axis=1)
    column_means = values.mean(axis=0)
    ms_rows = k * np.sum((row_means - grand) ** 2) / (n - 1)
    ms_columns = n * np.sum((column_means - grand) ** 2) / (k - 1)
    residual = values - row_means[:, None] - column_means[None, :] + grand
    ms_error = np.sum(residual**2) / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_columns - ms_error) / n
    return float((ms_rows - ms_error) / denominator) if abs(denominator) > 1e-12 else float("nan")


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    comparisons = np.sign(x[:, None] - y[None, :])
    return float(comparisons.mean())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize completed blinded ECG ratings")
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    key = pd.read_csv(args.key)
    frames = []
    for path in args.scores:
        frame = pd.read_csv(path)
        if "reviewer_id" not in frame or frame["reviewer_id"].isna().all():
            frame["reviewer_id"] = path.stem
        frames.append(frame)
    scores = pd.concat(frames, ignore_index=True)
    duplicate = scores.duplicated(["reviewer_id", "code"], keep=False)
    if duplicate.any():
        examples = scores.loc[duplicate, ["reviewer_id", "code"]].head(5)
        raise ValueError(
            "Each reviewer may score each ECG only once. Duplicate rows:\n"
            + examples.to_string(index=False)
        )
    merged = scores.merge(key[["code", "source"]], on="code", how="inner", validate="many_to_one")
    report: dict[str, Any] = {
        "num_reviewers": int(merged["reviewer_id"].nunique()),
        "num_unique_ecgs": int(merged["code"].nunique()),
        "metrics": {},
    }
    for column in SCORE_COLUMNS:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
        # The ECG, rather than each reviewer-ECG rating, is the independent
        # experimental unit.  Average reviewers first to avoid pseudo-replication
        # in the real-versus-generated test.
        item_scores = (
            merged.groupby(["code", "source"], as_index=False)[column]
            .mean()
            .dropna(subset=[column])
        )
        real = item_scores.loc[item_scores["source"] == "real", column].to_numpy(float)
        synthetic = item_scores.loc[
            item_scores["source"] == "generated", column
        ].to_numpy(float)
        if real.size and synthetic.size:
            test = stats.mannwhitneyu(real, synthetic, alternative="two-sided")
            metric_report = {
                "num_real_ecgs": int(real.size),
                "num_generated_ecgs": int(synthetic.size),
                "real_mean": float(real.mean()),
                "real_std": float(real.std(ddof=1)) if real.size > 1 else 0.0,
                "generated_mean": float(synthetic.mean()),
                "generated_std": float(synthetic.std(ddof=1)) if synthetic.size > 1 else 0.0,
                "mann_whitney_u": float(test.statistic),
                "p_value": float(test.pvalue),
                "cliffs_delta_real_minus_generated": _cliffs_delta(real, synthetic),
                "icc_2_1": _icc2(merged, column),
            }
        else:
            metric_report = {"error": "missing ratings"}
        report["metrics"][column] = metric_report

    guess = merged["guessed_source_real_or_synthetic"].astype(str).str.strip().str.lower()
    normalized = guess.replace({"synthetic": "generated", "fake": "generated"})
    valid = normalized.isin(["real", "generated"])
    correct = normalized[valid] == merged.loc[valid, "source"]
    chance_test = (
        stats.binomtest(int(correct.sum()), int(valid.sum()), p=0.5, alternative="two-sided")
        if valid.any()
        else None
    )
    report["source_guess"] = {
        "num_valid": int(valid.sum()),
        "accuracy": float(correct.mean()) if valid.any() else float("nan"),
        "chance_level": 0.5,
        "binomial_p_value": float(chance_test.pvalue) if chance_test else float("nan"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=True)
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
