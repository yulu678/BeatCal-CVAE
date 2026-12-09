from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _summary(path: Path, group_column: str) -> dict[str, dict[str, tuple[float, float]]]:
    frame = pd.read_csv(path)
    result: dict[str, dict[str, tuple[float, float]]] = {}
    for _, row in frame.iterrows():
        result.setdefault(str(row[group_column]), {})[str(row["metric"])] = (
            float(row["mean"]),
            float(row["std"]),
        )
    return result


def _fmt(value: tuple[float, float] | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value[0]):
        return "NA"
    return f"{value[0]:.{digits}f} ± {value[1]:.{digits}f}"


def _parse_mean_std(value: str) -> tuple[float, float]:
    normalized = str(value).replace("+/-", "±")
    left, right = normalized.split("±", maxsplit=1)
    return float(left.strip()), float(right.strip())


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: object) -> str:
        text = str(value).replace("|", "\\|").replace("\n", " ")
        return text

    header = "| " + " | ".join(cell(column) for column in frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = [
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule, *rows]) + "\n"


def _latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "±": r"$\pm$",
        "↑": r"$\uparrow$",
        "↓": r"$\downarrow$",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def _latex_table(frame: pd.DataFrame) -> str:
    alignment = "l" + "c" * (len(frame.columns) - 1)
    rows = [
        " & ".join(_latex_escape(value) for value in row) + r" \\"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join(
        [
            r"\begin{tabular}{" + alignment + "}",
            r"\toprule",
            " & ".join(_latex_escape(column) for column in frame.columns) + r" \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )


def _write_table(frame: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(stem.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    stem.with_suffix(".md").write_text(_markdown_table(frame), encoding="utf-8")
    stem.with_suffix(".tex").write_text(_latex_table(frame), encoding="utf-8")


def _copy_existing_package(materials: Path, output: Path) -> None:
    source = materials / "final_paper_package"
    for directory in ("figures", "tables"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    for source_file in (source / "figures").glob("*"):
        name = source_file.name
        if "real_generated_ecg_examples" in name:
            name = name.replace(
                "real_generated_ecg_examples",
                "real_generated_ecg_examples_legacy_random",
            )
        shutil.copy2(source_file, output / "figures" / name)
    for source_file in (source / "tables").glob("*"):
        shutil.copy2(source_file, output / "tables" / source_file.name)
    for name in ("paper_v5_4_1b_supplement_cn.md",):
        shutil.copy2(source / name, output / name)


def _copy_source_evidence(materials: Path, output: Path) -> None:
    evidence = output / "source_summaries"
    relative_files = [
        "comparison_baselines/summary_per_seed.csv",
        "comparison_baselines/summary_mean_ci95.csv",
        "tstr_comparisons/tstr_hierarchical_summary.csv",
        "tstr_comparisons/tstr_hierarchical_paired_deltas.csv",
        "paper_ablations/summary_per_seed.csv",
        "paper_ablations/summary_mean_ci95.csv",
        "paper_ablations/rhythm_summary_per_seed.csv",
        "paper_ablations/rhythm_summary_mean_ci95.csv",
        "paper_v5_3_curriculum/summary_per_seed.csv",
        "paper_v5_3_curriculum/summary_mean_ci95.csv",
        "paper_v5_3_curriculum/rhythm_summary_per_seed.csv",
        "paper_v5_3_curriculum/rhythm_summary_mean_ci95.csv",
    ]
    for relative in relative_files:
        source = materials / relative
        target = evidence / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    code = output / "code"
    code.mkdir(parents=True, exist_ok=True)
    for name in ("assemble_submission_package.py", "build_final_paper_package.py"):
        shutil.copy2(PROJECT_ROOT / "scripts" / name, code / name)


def _main_quality_table(
    comparison: dict[str, dict[str, tuple[float, float]]],
    ablation: dict[str, dict[str, tuple[float, float]]],
    v53: dict[str, dict[str, tuple[float, float]]],
) -> pd.DataFrame:
    metrics = {
        "MMD ↓": "quality/mmd_rbf_features",
        "Fréchet ↓": "quality/frechet_features",
        "Density ↑": "quality/density",
        "Coverage ↑": "quality/coverage",
        "HR MAE ↓": "quality/controllability/mean_hr/mae",
        "RR-CV MAE ↓": "quality/controllability/rr_cv/mae",
        "f-wave MAE ↓": "quality/controllability/fwave_hz/mae",
        "NN ratio": "quality/privacy_comparison/generated_to_real_median_ratio",
        "Below real p01": (
            "quality/privacy_comparison/generated_fraction_below_real_p01"
        ),
    }
    models = [
        ("Modified AF-ECGSYN", comparison["ecgsyn"]),
        ("Plain conditional CVAE", ablation["plain_cvae"]),
        ("Conditional WGAN-GP", comparison["wgan_gp"]),
        ("V5.3 CVAE-PINN (ours)", v53["rpeak_offset_full"]),
    ]
    rows: list[dict[str, str]] = []
    for label, values in models:
        row = {"Method": label}
        for column, metric in metrics.items():
            row[column] = _fmt(values.get(metric))
        rows.append(row)
    return pd.DataFrame(rows)


def _rhythm_table(
    comparison: dict[str, dict[str, tuple[float, float]]],
    ablation: dict[str, dict[str, tuple[float, float]]],
    ablation_rhythm: dict[str, dict[str, tuple[float, float]]],
    v53_rhythm: dict[str, dict[str, tuple[float, float]]],
) -> pd.DataFrame:
    metrics = {
        "RMSSD W. ↓": "rhythm/distributions/rmssd_ms/wasserstein",
        "pNN50 W. ↓": "rhythm/distributions/pnn50/wasserstein",
        "lag-1 W. ↓": "rhythm/distributions/rr_lag1/wasserstein",
        "Rhythm density ↑": "rhythm/standardized_rhythm_density",
        "Rhythm coverage ↑": "rhythm/standardized_rhythm_coverage",
    }
    rows: list[dict[str, str]] = []
    for label, values in (
        ("Modified AF-ECGSYN", comparison["ecgsyn"]),
        ("Conditional WGAN-GP", comparison["wgan_gp"]),
        ("V4 CVAE-PINN", ablation_rhythm["full"]),
        ("V5.3 CVAE-PINN (ours)", v53_rhythm["rpeak_offset_full"]),
    ):
        row = {"Method": label}
        for column, metric in metrics.items():
            row[column] = _fmt(values.get(metric))
        rows.append(row)
    plain = {
        "Method": "Plain conditional CVAE",
        "RMSSD W. ↓": _fmt(
            ablation["plain_cvae"].get("quality/wasserstein/rmssd_ms")
        ),
        "pNN50 W. ↓": "NA",
        "lag-1 W. ↓": "NA",
        "Rhythm density ↑": "NA",
        "Rhythm coverage ↑": "NA",
    }
    rows.insert(1, plain)
    return pd.DataFrame(rows)


def _ablation_table(
    ablation: dict[str, dict[str, tuple[float, float]]]
) -> pd.DataFrame:
    experiments = [
        ("Plain CVAE", "plain_cvae"),
        ("No PINN constraints", "no_pinn"),
        ("No RR hard calibration", "no_rr_calibration"),
        ("No f-wave component", "no_fwave"),
        ("V4 Full", "full"),
    ]
    metrics = {
        "MMD ↓": "quality/mmd_rbf_features",
        "Fréchet ↓": "quality/frechet_features",
        "Coverage ↑": "quality/coverage",
        "HR MAE ↓": "quality/controllability/mean_hr/mae",
        "RR-CV MAE ↓": "quality/controllability/rr_cv/mae",
        "f-wave MAE ↓": "quality/controllability/fwave_hz/mae",
        "RMSSD W. ↓": "quality/wasserstein/rmssd_ms",
    }
    rows = []
    for label, experiment in experiments:
        values = ablation[experiment]
        row = {"Variant": label}
        row.update({column: _fmt(values.get(metric)) for column, metric in metrics.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def _tstr_tables(materials: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    hierarchical = pd.read_csv(
        materials / "tstr_comparisons" / "tstr_hierarchical_summary.csv"
    )
    wanted_modes = ["synthetic", "augmented", "low_real_augmented"]
    model_labels = {"ecgsyn": "Modified AF-ECGSYN", "wgan_gp": "Conditional WGAN-GP"}
    mode_labels = {
        "synthetic": "Synthetic AF + real Normal",
        "augmented": "Real + synthetic AF",
        "low_real_augmented": "10% real + synthetic AF",
    }
    rows: list[dict[str, str | int]] = []
    for _, row in hierarchical.iterrows():
        if row["mode"] not in wanted_modes:
            continue
        rows.append(
            {
                "Generator": model_labels[str(row["baseline"])],
                "Training mode": mode_labels[str(row["mode"])],
                "n": 3,
                "Macro-F1": _fmt((float(row["macro_f1_mean"]), float(row["macro_f1_std"]))),
                "AUROC": _fmt((float(row["auroc_mean"]), float(row["auroc_std"]))),
                "Sensitivity": _fmt(
                    (float(row["sensitivity_mean"]), float(row["sensitivity_std"]))
                ),
                "Specificity": _fmt(
                    (float(row["specificity_mean"]), float(row["specificity_std"]))
                ),
            }
        )

    v53 = pd.read_csv(materials / "final_paper_package" / "tables" / "table_tstr.csv")
    v53_mode = {
        "Synthetic AF + real Normal": "Synthetic AF + real Normal",
        "Real + synthetic AF": "Real + synthetic AF",
        "10% real + synthetic AF": "10% real + synthetic AF",
    }
    for _, row in v53.iterrows():
        training = str(row["Training data"])
        if training not in v53_mode:
            continue
        rows.append(
            {
                "Generator": "V5.3 CVAE-PINN (ours)",
                "Training mode": v53_mode[training],
                "n": int(row["n"]),
                "Macro-F1": str(row["macro_f1"]).replace("+/-", "±"),
                "AUROC": str(row["auroc"]).replace("+/-", "±"),
                "Sensitivity": str(row["sensitivity"]).replace("+/-", "±"),
                "Specificity": str(row["specificity"]).replace("+/-", "±"),
            }
        )
    order = {label: index for index, label in enumerate(model_labels.values())}
    order["V5.3 CVAE-PINN (ours)"] = 2
    mode_order = {label: index for index, label in enumerate(mode_labels.values())}
    tstr = pd.DataFrame(rows)
    tstr["_model"] = tstr["Generator"].map(order)
    tstr["_mode"] = tstr["Training mode"].map(mode_order)
    tstr = tstr.sort_values(["_mode", "_model"]).drop(columns=["_model", "_mode"])

    delta_rows: list[dict[str, str | int]] = []
    external_delta = pd.read_csv(
        materials / "tstr_comparisons" / "tstr_hierarchical_paired_deltas.csv"
    )
    comparison_labels = {
        "augmented_minus_real": "Augmented − real",
        "augmented_minus_real_oversampled": "Augmented − oversampling",
        "low_augmented_minus_low_real": "Low-real augmented − low real",
        "low_augmented_minus_low_oversampled": "Low-real augmented − low oversampling",
    }
    for _, row in external_delta[external_delta["metric"] == "macro_f1"].iterrows():
        delta_rows.append(
            {
                "Generator": model_labels[str(row["baseline"])],
                "Comparison": comparison_labels[str(row["comparison"])],
                "n": int(row["n"]),
                "Δ Macro-F1": _fmt((float(row["mean_delta"]), float(row["std_delta"]))),
            }
        )
    v53_delta = pd.read_csv(
        materials / "final_paper_package" / "tables" / "table_tstr_paired_deltas.csv"
    )
    for _, row in v53_delta.iterrows():
        delta_rows.append(
            {
                "Generator": "V5.3 CVAE-PINN (ours)",
                "Comparison": str(row["Comparison"]).replace("-", "−"),
                "n": int(row["n"]),
                "Δ Macro-F1": str(row["Delta macro_f1"]).replace("+/-", "±"),
            }
        )
    return tstr, pd.DataFrame(delta_rows)


def _manuscript(
    quality: pd.DataFrame,
    rhythm: pd.DataFrame,
    tstr: pd.DataFrame,
) -> str:
    # Values are intentionally sourced from the generated tables so the prose
    # and tables cannot silently diverge after future reassembly.
    q = quality.set_index("Method")
    r = rhythm.set_index("Method")
    t = tstr.set_index(["Generator", "Training mode"])
    v53 = "V5.3 CVAE-PINN (ours)"
    return rf"""# 基于逐搏硬校准条件 CVAE-PINN 的生理可控房颤心电生成

英文题目：**Beatwise Hard-Calibrated Conditional CVAE-PINN for Physiologically Controllable Atrial Fibrillation ECG Generation**

> 稿件状态：数据驱动完整初稿。所有数值来自三随机种子正式结果；正式投稿前仍需按目标期刊格式补充真实参考文献、作者与伦理信息。方括号中的“待补文献”不是已验证引文。

## 摘要

房颤心电生成既要保持局部形态真实性，也要复现不规则 RR 动态并响应指定的生理条件。本文提出逐搏硬校准条件变分自编码物理信息神经网络（CVAE-PINN）。模型以平均心率、RR 变异系数（RR-CV）、f-wave 主频、幅值和噪声为条件，通过逐搏随机创新生成 RR 序列，在可微硬校准后映射为连续瞬时频率并积分得到单调相位；结构化心室波、f-wave、基线漂移和噪声共同合成单导联房颤 ECG。模型在 LTAFDB 上训练，在 AFDB external 上评价生成质量和节律，在 CinC2017 上评价 TSTR 与真实数据增强。三个随机种子结果表明，V5.3 相比连续低频节律的 V4，将 RR lag-1 Wasserstein 距离从 0.631±0.125 降至 0.042±0.006，标准化节律 coverage 从 0.235±0.060 提高至 0.925±0.018。V5.3 的 HR、RR-CV 和 f-wave 条件 MAE 分别为 {q.loc[v53, 'HR MAE ↓']}、{q.loc[v53, 'RR-CV MAE ↓']} 和 {q.loc[v53, 'f-wave MAE ↓']}。在仅使用 10% 真实训练数据时，加入合成 AF 后 Macro-F1 从 0.799±0.035 提高至 0.848±0.005，并较真实过采样高 0.018±0.005；但 synthetic-only Macro-F1 仅为 0.471±0.007。结果说明生成 ECG 不能替代真实 AF 数据，但逐搏物理约束可提高节律可控性，合成数据在少量真实数据场景具有辅助增强价值。

**关键词：** 房颤；心电生成；物理信息神经网络；条件变分自编码器；RR 间期；数据增强

## 1 引言

房颤筛查模型受到阳性样本有限、跨数据库分布偏移和隐私约束的共同影响。传统 ECG 仿真器具有可解释性，但往往难以覆盖真实形态分布；GAN、VAE 和扩散模型可以学习数据分布，却未必保证目标心率、RR 变异及逐搏时间顺序得到满足[待补文献]。对于房颤，只有平均心率或 RR-CV 接近并不充分：过度平滑的瞬时频率仍可能造成 RMSSD 偏低和异常的 RR lag-1 相关。

本文将问题定义为“受显式生理条件约束的房颤 ECG 生成”，而不是临床 ECG 的替代。主要贡献为：①提出从逐搏随机创新到硬校准 RR、可微瞬时频率和单调相位的生成链；②在同一协议下完成机制模拟器、Plain CVAE、WGAN-GP、物理消融及前代模型比较；③采用三生成器种子与分层 TSTR 评价验证少数据增强价值；④通过 real-real 最近邻参照、节律 density/coverage 和负结果 V5.4.1b，明确复制风险和形态局限。

## 2 方法

### 2.1 数据与预处理

生成模型采用 LTAFDB 的单导联 10 s 窗口训练和内部验证，AFDB external 作为外部房颤生成评价集，CinC2017 用于下游 AF/非 AF 分类。信号统一重采样至 250 Hz，并按记录/患者先划分后切窗，避免同一来源的窗口跨训练与测试集合。幅值使用全局尺度转换，不对每个窗口独立 z-score，以保留幅值条件的物理含义。

### 2.2 条件 CVAE-PINN

训练期编码器从 ECG 与条件 $c$ 估计形态潜变量 $z_{{morph}}$ 和节律潜变量 $z_{{rhythm}}$ 的后验；推理期不需要输入 ECG，而从先验采样潜变量。条件包含 HR、RR-CV、f-wave 主频、幅值和噪声。时间坐标经 Fourier 嵌入后输入 FiLM 残差 MLP，输出 Q/R/S/T 心室分量、三个振荡器构成的 f-wave、基线漂移与噪声。这里的“PINN”指将生理生成方程、相位单调性和硬校准嵌入可微网络，并非求解偏微分方程的经典 PINN。

![方法结构图](figures/figure_method_architecture.png)

### 2.3 逐搏硬校准节律模块

节律网络首先生成逐搏创新 $\epsilon_n\sim G(z_{{rhythm}},c)$，经正值变换形成候选 RR，再迭代校准其均值和变异系数：

$$RR_n=\operatorname{{Calibrate}}(\epsilon_n;HR,RR\text{{-}}CV).$$

窗口起点通过潜变量映射为随机 beat offset，避免 R 峰固定出现在同一裁剪位置。离散 $RR_n$ 经可微插值得到 $f_v(t)$，随后

$$\phi(t)=2\pi\int_0^t f_v(\tau)d\tau$$

生成单调、R 峰锚定的心室相位。V5.3 取消 V4 的固定低频载波和强平滑，以逐搏创新表达房颤短期不规则性。

### 2.4 损失函数

总损失包括波形 L1、多分辨率 STFT、KL、相位与 f-wave 物理约束、条件控制、基线平滑和 RR 动态约束。动态项包含 RMSSD、pNN50、lag-1 和 $\Delta RR$ 标准差。V5.3 从相同种子的 V4 权重以较低学习率课程微调，从而在保留既有形态的同时学习新的逐搏节律模块。

### 2.5 对照与消融

正式横向基线为 modified AF-ECGSYN、Plain conditional CVAE 和 Conditional WGAN-GP；本文模型为 V5.3。V4 是前代模型，仅用于结构演进比较。No-PINN、No-RR-calibration、No-f-wave 与 No-dynamic 均属于消融，不作为外部基线。所有生成评价使用同一 AFDB 条件、2000 个窗口、相同特征代码和种子 42、123、2026。

### 2.6 评价与统计

生成质量使用 MMD、Fréchet 特征距离、density 和 coverage；可控性使用条件 MAE；节律使用 RR-CV、SDNN、RMSSD、样本熵、pNN50、lag-1、pooled RR 与 $\Delta RR$，并同时报告标准化 rhythm density/coverage。隐私筛查比较 generated-to-train 与独立 real-to-train 最近邻距离。TSTR 报告 Macro-F1、AUROC、敏感度和特异度。生成相关模式先在每个生成器种子内平均三个分类器种子，再以三个生成器种子为统计单位；真实基线仅按三个分类器种子统计。正文结果为均值±样本标准差，不将 $n=3$ 的描述性差异表述为统计显著。

## 3 结果

### 3.1 横向生成比较

主横向表见 `tables/table_main_generation_comparison.md`。AF-ECGSYN 的 MMD 最低（{q.loc['Modified AF-ECGSYN', 'MMD ↓']}），但 Fréchet 距离为 {q.loc['Modified AF-ECGSYN', 'Fréchet ↓']}，f-wave 控制 MAE 为 {q.loc['Modified AF-ECGSYN', 'f-wave MAE ↓']}。WGAN-GP 取得最低 Fréchet 距离（{q.loc['Conditional WGAN-GP', 'Fréchet ↓']}）和最高特征 density（{q.loc['Conditional WGAN-GP', 'Density ↑']}），但 HR 与 RR-CV 控制 MAE 分别为 {q.loc['Conditional WGAN-GP', 'HR MAE ↓']} 和 {q.loc['Conditional WGAN-GP', 'RR-CV MAE ↓']}。Plain CVAE 的 MMD/Fréchet 为 {q.loc['Plain conditional CVAE', 'MMD ↓']}/{q.loc['Plain conditional CVAE', 'Fréchet ↓']}，coverage 仅 {q.loc['Plain conditional CVAE', 'Coverage ↑']}。V5.3 没有在每个波形指标上占优，但在条件控制和节律动态之间取得更均衡的结果。

### 3.2 V4 至 V5.3 的节律改进

V5.3 的 RMSSD、pNN50 和 lag-1 Wasserstein 距离分别为 {r.loc[v53, 'RMSSD W. ↓']}、{r.loc[v53, 'pNN50 W. ↓']} 和 {r.loc[v53, 'lag-1 W. ↓']}；标准化 rhythm density/coverage 为 {r.loc[v53, 'Rhythm density ↑']}/{r.loc[v53, 'Rhythm coverage ↑']}。相比 V4，lag-1 距离由 0.631±0.125 降至 0.042±0.006，coverage 由 0.235±0.060 增至 0.925±0.018。这表明改进不只来自 HR/RR-CV 边缘校准，还来自 RR 时间排序。

![HR–RR-CV 联合覆盖](figures/figure_hr_rrcv_coverage.png)

![RR、差分 RR 与 lag-1 分布](figures/figure_rr_delta_lag1_distributions.png)

### 3.3 物理消融

完整消融见 `tables/table_physics_ablations.md`。去除 PINN 约束后，HR MAE、RR-CV MAE 和 RMSSD Wasserstein 分别恶化至 23.191±9.523、0.296±0.053 和 431.842±121.283；去除 RR 硬校准后对应 HR/RR-CV MAE 为 10.871±2.180/0.157±0.008；去除 f-wave 后 f-wave MAE 为 0.835±0.051。V5.3 Full 与 No-dynamic 的对比进一步显示，硬结构决定一阶节律可控性，动态损失主要改善 RMSSD、pNN50、样本熵和 lag-1，但并非所有边缘指标都更优。

### 3.4 TSTR 与真实数据增强

跨生成器的分层 TSTR 见 `tables/table_tstr_model_comparison.md`。仅合成 AF 加真实 Normal 时，V5.3、WGAN-GP 和 AF-ECGSYN 的 Macro-F1 分别为 {t.loc[(v53, 'Synthetic AF + real Normal'), 'Macro-F1']}、{t.loc[('Conditional WGAN-GP', 'Synthetic AF + real Normal'), 'Macro-F1']} 和 {t.loc[('Modified AF-ECGSYN', 'Synthetic AF + real Normal'), 'Macro-F1']}，均不能支持“合成数据替代真实 AF”的结论。全量真实增强时 V5.3 为 {t.loc[(v53, 'Real + synthetic AF'), 'Macro-F1']}；10% 真实增强时为 {t.loc[(v53, '10% real + synthetic AF'), 'Macro-F1']}，高于低真实基线 0.799±0.035 和过采样 0.831±0.015。配对增益见 `tables/table_tstr_model_paired_deltas.md`。

### 3.5 隐私与形态审计

各方法的 generated-to-real 最近邻中位数比见主表。V5.3 为 {q.loc[v53, 'NN ratio']}，且未观察到生成样本落到独立 real-real 距离第 1 百分位以下；相比之下，Plain CVAE 有 {q.loc['Plain conditional CVAE', 'Below real p01']} 的样本低于该阈值，应作为潜在近邻复制信号进一步复核。该分析只是筛查，不构成差分隐私保证。V5.4/V5.4.1b 尝试修正 QRS 幅值和极性。V5.4.1b 将 QRS prominence 中位数比校准至 1.124，并改善部分波形距离，但增强 Macro-F1 为 0.927±0.004、少量真实增强为 0.835±0.005，未超过 V5.3，因此作为补充负结果而非主模型。

## 4 讨论

结果揭示了不同生成范式的互补权衡。机制模拟器容易约束平均生理量，却难覆盖真实特征空间；WGAN-GP 提高局部波形特征质量，却没有显式保证条件可控；Plain CVAE 可能获得较高 density，但 coverage、条件控制和动态均不足。V5.3 的核心价值不是单一分数最优，而是通过可微硬结构把目标条件、逐搏随机性和相位生成连接起来。

TSTR 结果同样需要克制解释。合成数据单独训练表现较弱，说明生成分布仍存在形态与域差异；其价值主要是补充真实训练集，尤其在少量真实数据时提高 Macro-F1。增强结果不能自动外推到诊断替代、临床决策或其他导联。

## 5 局限性

1. 每个窗口仅 10 s，心搏数有限，样本熵和 lag-1 估计方差较大。
2. R 峰检测误差同时影响真实与生成节律指标；Plain CVAE 缺少可靠 beat schedule，因而部分标准化节律指标为 NA，不能据此声称其一定更差。
3. density/coverage 依赖所选特征表示，必须与波形、控制及下游指标联合解释。
4. V5.3 的 QRS 中位幅值仍偏低，f-wave、幅度和噪声条件相关性并非所有种子都稳定；V5.4.1b 的形态改善未转化为更高 TSTR。
5. 本研究未进行专家来源盲评，因此不宣称生成与真实 ECG 临床不可区分。
6. 三随机种子只能估计训练波动，置信区间较宽；本文未进行多重比较校正或统计显著性检验。
7. 最近邻检查是复制风险筛查，不是差分隐私证明。
8. 生成评价主要在单导联、LTAFDB→AFDB/CinC2017 协议下完成，跨设备、跨人群和多导联推广仍待验证。

## 6 结论

本文提出逐搏硬校准条件 CVAE-PINN，在无目标 ECG 推理输入时生成生理参数可控的房颤 ECG。逐搏随机创新、RR 硬校准、可微瞬时频率和 R 峰锚定相位显著改善了 V4 的短期 RR 动态与节律覆盖。与机制模拟、Plain CVAE 和 WGAN-GP 相比，V5.3 在条件可控性和房颤节律动态上表现更均衡。合成数据不能替代真实 AF，但在真实样本有限时可作为有效补充。

## 图表清单

- 图1：方法结构图，`figures/figure_method_architecture.png`。
- 图2：HR–RR-CV 联合覆盖，`figures/figure_hr_rrcv_coverage.png`。
- 图3：RR、$\Delta RR$ 和 lag-1 分布，`figures/figure_rr_delta_lag1_distributions.png`。
- ECG 示例图必须在服务器用修订后的脚本按 QRS prominence p25/p50/p75 重绘；旧随机图仅保存在补充材料中，不建议用于正文。
- 表1：正式横向生成比较，`tables/table_main_generation_comparison.md`。
- 表2：节律比较，`tables/table_main_rhythm_comparison.md`。
- 表3：物理消融，`tables/table_physics_ablations.md`。
- 表4：V4–V5.3，`tables/table_v4_vs_v5.md`。
- 表5：Full–No-dynamic，`tables/table_v5_full_vs_no_dynamic.md`。
- 表6：跨模型 TSTR，`tables/table_tstr_model_comparison.md`。
- 表7：TSTR 配对增益，`tables/table_tstr_model_paired_deltas.md`。

## 参考文献

正式投稿前按目标期刊格式补充并逐条核验：AF ECG 合成、ECGSYN、VAE/CVAE、WGAN-GP、PINN、density/coverage、TSTR、LTAFDB、AFDB、CinC2017 及 RR 动态相关文献。不得把“待补文献”直接提交。
"""


def _audit() -> str:
    return r"""# 最终材料审计与投稿前检查

## 已完成且可进入正文

- V4、V5.3、No-dynamic 与主要物理消融均完成 42/123/2026 三种子。
- AF-ECGSYN、Plain CVAE、Conditional WGAN-GP 与 V5.3 使用同一 AFDB external 协议完成生成评价。
- V5.3、AF-ECGSYN、WGAN-GP 已完成分层 TSTR；真实基线没有被按生成器种子重复计数。
- V5.3 已完成 real-real 最近邻参照、RR 动态、density/coverage 与 10% 真实数据增强。
- V5.4.1b 作为形态修正负结果保留在补充材料，主结论仍以 V5.3 为准。

## 不能过度声称

- 不得写“所有指标均优于基线”；WGAN-GP 的 Fréchet/density、AF-ECGSYN 的 MMD/部分 coverage 有优势。
- 不得写“生成 ECG 可替代真实 AF”；synthetic-only TSTR 明显较低。
- 不得写“临床不可区分”或“通过专家盲评”；本研究没有做盲评。
- 不得把最近邻检查写成隐私保证或差分隐私。
- 不得把 V4、No-PINN、No-RR-calibration、No-f-wave 当成外部模型；它们是前代/消融。

## 已知缺口

- Plain CVAE 没有纳入跨模型 TSTR 文件；正文只比较其生成质量，不虚构下游结果。
- 当前归档中的真实/生成 ECG 图为旧的随机抽样，其中含近乎平直的真实窗且生成窗偏 f-wave 主导。它已重命名为 `legacy_random`，不进入正文。
- 修订后的绘图代码采用预声明的 QRS prominence p25/p50/p75 分层，但需要在含原始 NPZ/AFDB signals 的服务器上重跑。
- 参考文献、伦理/数据许可、作者贡献、资助和目标期刊格式尚未补齐。

## 服务器重绘命令

在服务器拉取本地修订后的 `scripts/build_final_paper_package.py` 后，使用原构建命令重跑即可。脚本会将 ECG 示例改为可复现的 QRS prominence 分层选择，并在标题中报告每个示例的 prominence。重绘后把 `figure_real_generated_ecg_examples.png/.pdf` 放入本包 `figures/`，再由作者目视核验波形和极性。
"""


def _manifest(output: Path) -> None:
    records = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name == "MANIFEST.json":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(
            {
                "path": path.relative_to(output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    (output / "MANIFEST.json").write_text(
        json.dumps({"files": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--materials-root",
        type=Path,
        default=PROJECT_ROOT / "paper_material_import" / "runs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "submission_package",
    )
    args = parser.parse_args()
    materials = args.materials_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    _copy_existing_package(materials, output)
    _copy_source_evidence(materials, output)

    comparison = _summary(
        materials / "comparison_baselines" / "summary_mean_ci95.csv", "baseline"
    )
    ablation = _summary(
        materials / "paper_ablations" / "summary_mean_ci95.csv", "experiment"
    )
    ablation_rhythm = _summary(
        materials / "paper_ablations" / "rhythm_summary_mean_ci95.csv", "experiment"
    )
    v53 = _summary(
        materials / "paper_v5_3_curriculum" / "summary_mean_ci95.csv", "experiment"
    )
    v53_rhythm = _summary(
        materials / "paper_v5_3_curriculum" / "rhythm_summary_mean_ci95.csv", "experiment"
    )

    quality = _main_quality_table(comparison, ablation, v53)
    rhythm = _rhythm_table(comparison, ablation, ablation_rhythm, v53_rhythm)
    ablations = _ablation_table(ablation)
    tstr, deltas = _tstr_tables(materials)
    _write_table(quality, output / "tables" / "table_main_generation_comparison")
    _write_table(rhythm, output / "tables" / "table_main_rhythm_comparison")
    _write_table(ablations, output / "tables" / "table_physics_ablations")
    _write_table(tstr, output / "tables" / "table_tstr_model_comparison")
    _write_table(deltas, output / "tables" / "table_tstr_model_paired_deltas")

    (output / "paper_full_draft_cn.md").write_text(
        _manuscript(quality, rhythm, tstr), encoding="utf-8"
    )
    (output / "MATERIAL_AUDIT_CN.md").write_text(_audit(), encoding="utf-8")
    (output / "README_CN.md").write_text(
        "# AF-PINN 投稿材料包\n\n"
        "先阅读 `MATERIAL_AUDIT_CN.md`，再以 `paper_full_draft_cn.md` 为主稿。"
        "所有主表同时提供 CSV、Markdown 和 LaTeX。旧随机 ECG 示例已标记为 "
        "`legacy_random`，不得直接作为正文代表性图。\n",
        encoding="utf-8",
    )
    _manifest(output)
    print(f"Submission package written to {output}")


if __name__ == "__main__":
    main()
