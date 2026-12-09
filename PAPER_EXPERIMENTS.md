# AF-PINN 论文实验执行手册

本手册固定使用 V4 的硬校准节律生成器，并将所有论文比较限制在同一数据划分、网络宽度、
优化器、训练轮数和评价样本数下。正式结果目录与探索阶段的 `runs/mvp_v*` 分开。

## 0. 环境

```bash
cd /home/chenpei/af_pinn_gen_research
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p runs/paper_ablations runs/tstr_v4 runs/final_reports
```

任意时刻可检查五项实验完成度；它只读结果文件，不会启动训练：

```bash
python3 scripts/check_paper_progress.py
```

## 1. 五组公平消融 × 三个随机种子

实验组：

| 名称 | 唯一改变 |
|---|---|
| `plain_cvae` | 自由波形 CVAE，仅 L1+KL |
| `no_pinn` | 同容量自由波形 CVAE，保留 MR-STFT，但去掉全部物理约束 |
| `no_rr_calibration` | 保留相位积分，只去掉 HR/RR-CV 硬校准 |
| `no_fwave` | 完整模型去掉 f-wave 分支及相关损失 |
| `full` | 完整 V4 |

所有实验从头训练，不使用 `--init-from`，避免物理预训练对消融组造成信息泄漏。统一协议为
最多 50 epoch、相同学习率、batch size、早停和模型选择规则。

先检查命令：

```bash
python3 scripts/run_ablation.py --dry-run --device cuda
```

顺序运行 15 个训练任务：

```bash
nohup python3 -u scripts/run_ablation.py \
  --seeds 42 123 2026 \
  --device cuda \
  --skip-completed \
  > runs/paper_ablations/train_all.log 2>&1 &
echo $! > runs/paper_ablations/train_all.pid
```

监控：

```bash
tail -f runs/paper_ablations/train_all.log
```

训练完成后，在相同 AFDB 条件、相同样本数下评价，并计算 real-real 隐私参照：

```bash
nohup python3 -u scripts/evaluate_ablation.py \
  --seeds 42 123 2026 \
  --num-samples 2000 \
  --device cuda \
  --skip-existing \
  > runs/paper_ablations/evaluate_all.log 2>&1 &
echo $! > runs/paper_ablations/evaluate_all.pid
```

主要输出：

```text
runs/paper_ablations/summary_per_seed.csv
runs/paper_ablations/summary_mean_ci95.csv
```

## 2. 最终模型的 real-real 隐私参考

正式主模型固定为三种子实验中预先指定的 `full/seed_42`，不再使用探索阶段的
`runs/mvp_v4` 结果。第 1 步的批量评价已经为每个种子计算了 real-real 参照；下面的命令
把主模型结果复制到统一的最终报告目录：

```bash
mkdir -p runs/final_reports
cp runs/paper_ablations/full/seed_42/afdb_matched_quality.json \
  runs/final_reports/privacy_with_real_reference.json
```

`generated_to_real_median_ratio` 接近 1 表示生成样本与训练集的距离处于真实留出样本的正常
尺度；`generated_fraction_below_real_p01` 很高则提示潜在复制风险，需要人工检查最近邻对。
该指标是筛查，不等同于差分隐私保证。

## 3. CinC2017 TSTR 与真实数据增强

生成足量 AF 样本：

```bash
python3 -m af_pinn_gen.generate \
  --checkpoint runs/paper_ablations/full/seed_42/best.pt \
  --output runs/tstr_v4/synthetic_af_4000.npz \
  --num-samples 4000 \
  --seed 202603 \
  --device cuda
```

运行三个分类器随机种子：

```bash
nohup python3 -u scripts/run_tstr_multiseed.py \
  --cinc-root data/processed/cinc2017 \
  --generated runs/tstr_v4/synthetic_af_4000.npz \
  --output-dir runs/tstr_v4 \
  --seeds 42 123 2026 \
  --epochs 25 \
  --device cuda \
  --skip-existing \
  > runs/tstr_v4/run.log 2>&1 &
echo $! > runs/tstr_v4/run.pid
```

七种模式包括真实训练、生成 AF+真实 Normal、真实+生成、真实重复采样、10%真实、
10%真实+生成、10%真实重复采样。由于本项目只生成 AF，`synthetic` 不是全类别纯合成
TSTR，论文中必须写成“synthetic AF + real Normal”。输出：

```text
runs/tstr_v4/all_results.json
runs/tstr_v4/summary_mean_ci95.csv
runs/tstr_v4/paired_deltas.csv
```

生成增强必须同时优于相同基线，并优于增加同数量重复真实 AF 的对照，才能支持“合成数据
具有额外价值”的结论。最直接的配对比较已写入 `paired_deltas.csv` 中的
`augmented_minus_oversampled` 和 `low_augmented_minus_low_oversampled`。

## 4. 来源盲法 ECG 图形评价

```bash
python3 scripts/create_blind_review.py \
  --generated runs/paper_ablations/full/seed_42/generated_afdb_matched.npz \
  --real-root data/processed/afdb \
  --real-split external \
  --output-dir runs/final_reports/blind_review \
  --num-per-source 25 \
  --seed 2026
```

将 `blind_ecg_book.pdf` 和复制后的评分表交给至少两名评审者；不要发送
`answer_key.csv`。全部评分锁定后运行：

```bash
python3 scripts/summarize_blind_review.py \
  --key runs/final_reports/blind_review/answer_key.csv \
  --scores reviewer_1.csv reviewer_2.csv \
  --output runs/final_reports/blind_review/summary.json
```

报告两组评分均值、Mann-Whitney U、Cliff's delta、ICC(2,1) 和来源猜测准确率。组间检验
先对同一 ECG 的多评审评分求均值，再以 ECG 为独立单位，避免把“评审者×ECG”重复评分
误当作独立样本。该设计是评审者对来源设盲，不应误写成临床试验意义上的“双盲”。

## 5. RR 动力学和 coverage 局限性

```bash
python3 scripts/analyze_rhythm_coverage.py \
  --generated runs/paper_ablations/full/seed_42/generated_afdb_matched.npz \
  --real-root data/processed/afdb \
  --real-split external \
  --output-dir runs/final_reports/rhythm_coverage \
  --maximum 512 \
  --seed 42
```

输出包括 pooled RR、相邻 RR 差、SDNN、RMSSD、pNN50、样本熵、lag-1 自相关的
Wasserstein/KS，七维节律空间的 density/coverage，以及 HR×RR-CV 四分位网格覆盖率。

10 秒窗口的样本熵和自相关估计噪声较大；边际 RR-CV 一致不代表 RR 时间顺序正确；
coverage 依赖特征表示；R 峰检测误差会同时影响真实和生成信号。论文必须明确这些边界。

## 6. 结果判定

完整模型至少应满足：

- 三个种子 HR、RR-CV、f-wave 控制均稳定；
- 相比 `no_rr_calibration`，RR-CV MAE显著下降且 coverage 不恶化；
- 相比 `no_pinn`，物理残差下降且真实性没有明显牺牲；
- TSTR 和增强结果的置信区间支持增益，并优于重复采样对照；
- 盲法生理评分无灾难性下降，来源猜测接近随机；
- 最近邻比例未显示异常训练样本复制；
- 对 RMSSD、样本熵和 coverage 未达到真实分布的部分如实报告。

## 7. WGAN-GP 启动门槛（本阶段不运行）

只有五项实验全部完成后才做决策。若三个种子的 HR、RR-CV、f-wave 控制和物理残差稳定，
但同时出现下列任一真实性问题，才进入 V4 + WGAN-GP critic 精修：

- 外部 AFDB coverage 持续偏低，且不是单一种子异常；
- 盲评中生成 ECG 的生理合理性/AF 相似度明显低于真实 ECG，或伪迹评分明显更高；
- 专家能以明显高于随机水平判断来源；
- RR 动力学边际已接近真实，但局部 QRS/T 形态仍是主要失败来源。

若控制指标本身不稳定，应先修复当前生成器，不能用 GAN 掩盖问题；若主要失败是 RMSSD、
样本熵或 RR 时序相关，则 WGAN-GP 也不是首选，应先改节律模块。WGAN-GP 阶段必须保留
当前 hard-calibrated phase 和 f-wave 约束，并与未精修的 V4 使用同一评价协议。
