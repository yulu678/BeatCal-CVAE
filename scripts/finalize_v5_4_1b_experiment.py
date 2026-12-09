from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _summary_value(
    rows: Sequence[Mapping[str, str]], mode: str, metric: str
) -> tuple[float, float, int]:
    selected = [
        row
        for row in rows
        if row.get("mode") == mode and row.get("metric") == metric
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one row for mode={mode}, metric={metric}; "
            f"found {len(selected)}"
        )
    row = selected[0]
    return float(row["mean"]), float(row["std"]), int(row["n"])


def _format(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def _format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.6f} +/- {std:.6f}"


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: Sequence[Mapping[str, object]]) -> str:
    if not rows:
        return ""
    fields = list(rows[0].keys())
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join("---" for _ in fields) + " |"
    body = [
        "| " + " | ".join(str(row.get(field, "")) for field in fields) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body]) + "\n"


def _latex_escape(value: object) -> str:
    text = str(value)
    for source, target in (
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("+/-", r"$\pm$"),
    ):
        text = text.replace(source, target)
    return text


def _latex_table(rows: Sequence[Mapping[str, object]]) -> str:
    if not rows:
        return ""
    fields = list(rows[0].keys())
    lines = [
        rf"\begin{{tabular}}{{{'l' + 'c' * (len(fields) - 1)}}}",
        r"\toprule",
        " & ".join(_latex_escape(field) for field in fields) + r" \\",
        r"\midrule",
    ]
    lines.extend(
        " & ".join(_latex_escape(row.get(field, "")) for field in fields)
        + r" \\"
        for row in rows
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _save_table_bundle(
    table_dir: Path, stem: str, rows: list[dict[str, object]]
) -> None:
    _write_csv(table_dir / f"{stem}.csv", rows)
    (table_dir / f"{stem}.md").write_text(
        _markdown_table(rows), encoding="utf-8"
    )
    (table_dir / f"{stem}.tex").write_text(
        _latex_table(rows), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the V5.4.1b screening decision and create paper-ready "
            "supplementary tables"
        )
    )
    parser.add_argument(
        "--screen-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs"
            / "paper_v5_4_1b_qrs"
            / "screen"
            / "seed_42"
        ),
    )
    parser.add_argument(
        "--paper-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "final_paper_package",
    )
    parser.add_argument("--v5-3-augmented-f1", type=float, default=0.930878)
    parser.add_argument(
        "--v5-3-low-augmented-f1", type=float, default=0.848400
    )
    args = parser.parse_args()

    root = args.screen_root.resolve()
    audit = _read_json(root / "morphology_audit.json")
    quality = _read_json(root / "afdb_quality.json")
    rhythm = _read_json(root / "rhythm_coverage" / "rhythm_coverage.json")
    preliminary_gate = _read_json(root / "preliminary_gate.json")
    tstr_rows = _read_csv(root / "tstr" / "summary_mean_ci95.csv")

    modes = [
        "real",
        "synthetic",
        "augmented",
        "real_oversampled",
        "low_real",
        "low_real_augmented",
        "low_real_oversampled",
    ]
    tstr: dict[str, dict[str, float | int]] = {}
    for mode in modes:
        mean, std, n = _summary_value(tstr_rows, mode, "macro_f1")
        tstr[mode] = {"mean": mean, "std": std, "n": n}

    prominence = audit["qrs_prominence_mv"]
    extreme = audit["extreme_p99_5_minus_p00_5_mv"]
    qrs_median_ratio = (
        float(prominence["generated"]["p50"])
        / float(prominence["real"]["p50"])
    )
    qrs_p90_ratio = (
        float(prominence["generated"]["p90"])
        / float(prominence["real"]["p90"])
    )
    qrs_p99_ratio = (
        float(prominence["generated"]["p99"])
        / float(prominence["real"]["p99"])
    )
    augmented = float(tstr["augmented"]["mean"])
    real = float(tstr["real"]["mean"])
    oversampled = float(tstr["real_oversampled"]["mean"])
    low_augmented = float(tstr["low_real_augmented"]["mean"])
    low_real = float(tstr["low_real"]["mean"])
    low_oversampled = float(tstr["low_real_oversampled"]["mean"])

    checks = {
        "internal_schedule_unchanged": bool(
            audit["rhythm_schedule_check"]["unchanged"]
        ),
        "qrs_median_ratio_in_0.8_to_1.2": 0.8 <= qrs_median_ratio <= 1.2,
        "qrs_p90_ratio_at_most_1.25": qrs_p90_ratio <= 1.25,
        "qrs_p99_ratio_at_most_1.25": qrs_p99_ratio <= 1.25,
        "augmented_f1_reaches_v5.3": augmented >= args.v5_3_augmented_f1,
        "low_augmented_f1_reaches_v5.3": (
            low_augmented >= args.v5_3_low_augmented_f1
        ),
        "low_augmented_beats_oversampling": low_augmented > low_oversampled,
    }
    promoted = all(checks.values())
    decision = {
        "candidate": "V5.4.1b training-driven hard QRS calibration",
        "screening_generator_seed": 42,
        "classifier_seeds": [42, 123, 2026],
        "promoted_to_formal_three_generator_seeds": promoted,
        "status": (
            "promoted" if promoted else "retained_as_supplementary_not_promoted"
        ),
        "main_paper_model": "V5.3 CVAE-PINN",
        "checks": checks,
        "preliminary_gate_passed": bool(preliminary_gate["passed"]),
        "qrs_prominence_ratios": {
            "p50": qrs_median_ratio,
            "p90": qrs_p90_ratio,
            "p99": qrs_p99_ratio,
        },
        "tstr_macro_f1": tstr,
        "tstr_deltas": {
            "augmented_minus_real": augmented - real,
            "augmented_minus_oversampling": augmented - oversampled,
            "augmented_minus_v5.3": augmented - args.v5_3_augmented_f1,
            "low_augmented_minus_low_real": low_augmented - low_real,
            "low_augmented_minus_low_oversampling": (
                low_augmented - low_oversampled
            ),
            "low_augmented_minus_v5.3": (
                low_augmented - args.v5_3_low_augmented_f1
            ),
        },
        "quality": {
            "mmd_rbf_features": quality["mmd_rbf_features"],
            "frechet_features": quality["frechet_features"],
            "density": quality["density"],
            "coverage": quality["coverage"],
        },
        "rhythm": {
            "density": rhythm["standardized_rhythm_density"],
            "coverage": rhythm["standardized_rhythm_coverage"],
            "rmssd_wasserstein_ms": rhythm["distributions"]["rmssd_ms"][
                "wasserstein"
            ],
            "rr_lag1_wasserstein": rhythm["distributions"]["rr_lag1"][
                "wasserstein"
            ],
        },
    }
    (root / "final_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    table_dir = args.paper_root.resolve() / "tables"
    morphology_rows = [
        {
            "Metric": "QRS prominence p10 (mV)",
            "Real AF": _format(float(prominence["real"]["p10"]), 3),
            "V5.4.1b seed 42": _format(
                float(prominence["generated"]["p10"]), 3
            ),
        },
        {
            "Metric": "QRS prominence p50 (mV)",
            "Real AF": _format(float(prominence["real"]["p50"]), 3),
            "V5.4.1b seed 42": _format(
                float(prominence["generated"]["p50"]), 3
            ),
        },
        {
            "Metric": "QRS prominence p90 (mV)",
            "Real AF": _format(float(prominence["real"]["p90"]), 3),
            "V5.4.1b seed 42": _format(
                float(prominence["generated"]["p90"]), 3
            ),
        },
        {
            "Metric": "QRS prominence p99 (mV)",
            "Real AF": _format(float(prominence["real"]["p99"]), 3),
            "V5.4.1b seed 42": _format(
                float(prominence["generated"]["p99"]), 3
            ),
        },
        {
            "Metric": "Extreme span p50 (mV)",
            "Real AF": _format(float(extreme["real"]["p50"]), 3),
            "V5.4.1b seed 42": _format(
                float(extreme["generated"]["p50"]), 3
            ),
        },
        {
            "Metric": "Positive QRS fraction",
            "Real AF": _format(
                float(audit["qrs_positive_polarity_fraction"]["real"]), 3
            ),
            "V5.4.1b seed 42": _format(
                float(audit["qrs_positive_polarity_fraction"]["generated"]),
                3,
            ),
        },
        {
            "Metric": "MMD",
            "Real AF": "reference",
            "V5.4.1b seed 42": _format(float(quality["mmd_rbf_features"]), 3),
        },
        {
            "Metric": "Frechet feature distance",
            "Real AF": "reference",
            "V5.4.1b seed 42": _format(float(quality["frechet_features"]), 3),
        },
        {
            "Metric": "Feature density",
            "Real AF": "reference",
            "V5.4.1b seed 42": _format(float(quality["density"]), 3),
        },
        {
            "Metric": "Feature coverage",
            "Real AF": "reference",
            "V5.4.1b seed 42": _format(float(quality["coverage"]), 3),
        },
    ]
    _save_table_bundle(
        table_dir, "table_v5_4_1b_morphology_sensitivity", morphology_rows
    )

    labels = {
        "real": "Real",
        "synthetic": "Synthetic AF + real Normal",
        "augmented": "Real + V5.4.1b AF",
        "real_oversampled": "Real AF oversampling",
        "low_real": "10% real",
        "low_real_augmented": "10% real + V5.4.1b AF",
        "low_real_oversampled": "10% real AF oversampling",
    }
    tstr_table = [
        {
            "Training data": labels[mode],
            "n classifier seeds": int(tstr[mode]["n"]),
            "Macro-F1": _format_mean_std(
                float(tstr[mode]["mean"]), float(tstr[mode]["std"])
            ),
        }
        for mode in modes
    ]
    _save_table_bundle(
        table_dir, "table_v5_4_1b_tstr_sensitivity", tstr_table
    )

    supplement = f"""# V5.4.1b 形态硬校准补充实验

## 实验定位

V5.4.1b 是在 V5.4 seed 42 上进行的零训练、训练集驱动形态敏感性分析，
不替代三种子正式主模型 V5.3。校准映射仅由 LTAFDB 训练集的幅值条件和注释锚定
QRS prominence 拟合，并对完整 ECG 采用统一的全局导联极性变换。该实验使用一个
生成器种子和三个分类器种子，因此只能用于候选筛选和机制分析。

## 结果

硬校准后，生成 QRS prominence 中位数由外部真实 AF 的
{float(prominence['real']['p50']):.3f} mV 对应到 {float(prominence['generated']['p50']):.3f} mV，
中位数比为 {qrs_median_ratio:.3f}；生成与真实正向 QRS 比例分别为
{float(audit['qrs_positive_polarity_fraction']['generated']):.3f} 和
{float(audit['qrs_positive_polarity_fraction']['real']):.3f}。内部 beat RR、起始偏移和
beat mask 逐元素不变。MMD、Fréchet 距离、density 和 coverage 分别为
{float(quality['mmd_rbf_features']):.3f}、{float(quality['frechet_features']):.3f}、
{float(quality['density']):.3f} 和 {float(quality['coverage']):.3f}。

然而，下游筛选未达到晋级标准。全量真实增强 Macro-F1 为
{augmented:.6f} +/- {float(tstr['augmented']['std']):.6f}，低于 V5.3 的
{args.v5_3_augmented_f1:.6f}；10% 真实增强为
{low_augmented:.6f} +/- {float(tstr['low_real_augmented']['std']):.6f}，低于 V5.3 的
{args.v5_3_low_augmented_f1:.6f}。低数据增强平均比过采样高
{low_augmented - low_oversampled:.6f}，但该优势在三个分类器种子间不一致。
因此 V5.4.1b 不进入三生成器种子正式实验，V5.3 继续作为论文主模型。

## 讨论边界

该补充实验表明，QRS 幅度分布、全局极性和通用特征空间距离的改善并不保证下游
分类增强同步提高，提示波形真实性与任务效用之间存在权衡。生成 QRS 的 p90 和 p99
仍仅为真实数据的 {qrs_p90_ratio:.3f} 和 {qrs_p99_ratio:.3f}，高幅尾部偏窄；硬增益
p90 达到预设上限，提示 LTAFDB 到 AFDB 存在幅值域偏移。此外，形态变化会改变
R 峰检测器的响应，即使内部 RR schedule 完全不变，检测器派生的 RR 指标仍可能出现
小幅变化。该结果应作为补充敏感性分析报告，不应表述为 V5.4.1b 优于 V5.3。
"""
    paper_root = args.paper_root.resolve()
    paper_root.mkdir(parents=True, exist_ok=True)
    (paper_root / "paper_v5_4_1b_supplement_cn.md").write_text(
        supplement, encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))
    print(f"saved {root / 'final_decision.json'}")
    print(f"supplementary paper assets written under {paper_root}")


if __name__ == "__main__":
    main()
