# AF-PINN 最终论文结果包

本流程整理以下正式材料：

- V4 Full 与 V5.3 Full 对比表；
- V5.3 Full 与 No-dynamic 消融表；
- CinC2017 TSTR 与真实数据增强表；
- HR–RR-CV 联合覆盖图；
- RR、相邻 RR 差与 lag-1 分布图；
- 随机真实/生成 ECG 示例图；
- V5.3 方法结构图；
- 中文方法、实验、结果、讨论与结论初稿。

## 1. 补齐 V4 三种子节律汇总

V4 原有 `evaluate_ablation.py` 只生成质量与物理指标汇总。为了与 V5.3 进行公平的三种子
节律比较，需要为 V4 Full 补充相同的 RR 分析：

```bash
cd /home/chenpei/af_pinn_gen_research

python3 -u scripts/evaluate_v5_3.py \
  --runs-root runs/paper_ablations \
  --experiments full \
  --seeds 42 123 2026 \
  --afdb-root data/processed/afdb \
  --ltafdb-root data/processed/ltafdb \
  --num-samples 2000 \
  --device cuda \
  --skip-quality-evaluation \
  --skip-existing
```

应产生：

```text
runs/paper_ablations/rhythm_summary_per_seed.csv
runs/paper_ablations/rhythm_summary_mean_ci95.csv
```

这一步只复用已有 V4 生成归档并补充 RR 分析，不会覆盖包含全部 V4 消融实验的
`summary_per_seed.csv` 和 `summary_mean_ci95.csv`。

## 2. 一键生成最终结果包

```bash
python3 scripts/build_final_paper_package.py \
  --v4-root runs/paper_ablations \
  --v5-root runs/paper_v5_3_curriculum \
  --tstr-root runs/tstr_v5_3 \
  --generated runs/paper_v5_3_curriculum/rpeak_offset_full/seed_42/generated_afdb_matched.npz \
  --real-root data/processed/afdb \
  --real-split external \
  --maximum 2000 \
  --seed 2026 \
  --output-dir runs/final_paper_package
```

主要输出：

```text
runs/final_paper_package/
├── MANIFEST.json
├── paper_methods_experiments_results_cn.md
├── tables/
│   ├── table_v4_vs_v5.csv/.md/.tex
│   ├── table_v5_full_vs_no_dynamic.csv/.md/.tex
│   ├── table_tstr.csv/.md/.tex
│   ├── table_tstr_paired_deltas.csv/.md/.tex
│   └── tstr_all_63_runs.csv
└── figures/
    ├── figure_hr_rrcv_coverage.png/.pdf
    ├── figure_rr_delta_lag1_distributions.png/.pdf
    ├── figure_real_generated_ecg_examples.png/.pdf
    └── figure_method_architecture.png/.pdf
```

## 3. TSTR 统计口径

三个生成器目录中的 `real`、`real_oversampled`、`low_real` 和
`low_real_oversampled` 完全不依赖生成器，不能把它们重复计算成 9 个独立实验。

脚本采用以下口径：

- 真实基线：以 3 个分类器种子作为统计单位；
- 生成相关方案：先在每个生成器种子内平均 3 个分类器种子，再对 3 个生成器种子报告
  均值和样本标准差；
- 配对差值：先在相同分类器种子内相减，再在生成器种子内平均，最终以 3 个生成器种子
  为统计单位。

`tstr_all_63_runs.csv` 保留全部原始结果，便于补充材料复核。

## 4. 论文表述边界

- 可以结论：V5.3 改善逐搏 RR 动态与节律覆盖度；合成 AF 在少量真实数据场景下具有
  辅助增强价值。
- 不应结论：合成 ECG 可以替代真实 AF；Full 在所有 RR 指标上都优于 No-dynamic；
  未经专家评价的生成 ECG 与真实 ECG 在临床上不可区分。
- 本研究不做盲评，应在局限性中明确“未评价专家感知的临床真实性”。

## 5. 定稿 V5.4.1b 补充敏感性实验

V5.4.1b 改善了 QRS 幅度、极性和特征空间距离，但 seed 42 候选的三分类器种子
TSTR 未达到 V5.3 晋级门槛，因此不进入三生成器种子正式实验。V5.3 仍为论文主模型，
V5.4.1b 仅作为“形态真实性与下游效用不完全一致”的补充结果。

在服务器已有 V5.4.1b 审计和 TSTR 输出后运行：

```bash
python3 scripts/finalize_v5_4_1b_experiment.py \
  --screen-root runs/paper_v5_4_1b_qrs/screen/seed_42 \
  --paper-root runs/final_paper_package
```

新增输出：

```text
runs/paper_v5_4_1b_qrs/screen/seed_42/final_decision.json
runs/final_paper_package/paper_v5_4_1b_supplement_cn.md
runs/final_paper_package/tables/table_v5_4_1b_morphology_sensitivity.csv/.md/.tex
runs/final_paper_package/tables/table_v5_4_1b_tstr_sensitivity.csv/.md/.tex
```

这些补充表只使用一个生成器种子，不能与 V5.3 的三生成器种子正式结果使用相同的
统计表述。正文应继续以 V5.3 正式结果为主，V5.4.1b 放入补充材料或讨论部分。
