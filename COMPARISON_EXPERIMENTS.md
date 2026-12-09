# AF ECG 横向对比实验

最终独立外部模型横向比较固定为四类方法：

| 方法 | 角色 | 随机性单位 |
|---|---|---|
| ECGSYN | 传统机制模拟基线 | 3 个生成种子 |
| Pulse2Pulse GAN | 独立 ECG 专用 GAN | 3 个训练/生成种子 |
| SSSD-ECG | 独立 ECG 扩散模型 | 3 个训练/生成种子 |
| CVAE-PINN (Ours) | 本文方法 | 已完成的 3 个训练/生成种子 |

`plain_cvae`、`no_pinn`、`no_rr_calibration`、`no_fwave` 和 `no_dynamic` 继续作为消融，
不能在论文中冒充完全独立的外部方法基线。旧的自实现 Conditional WGAN-GP 可保留为开发
记录，但不进入新版论文主表。完整运行命令见 `EXTERNAL_BASELINES_RUNBOOK_CN.md`。

所有方法统一使用：LTAFDB 训练、AFDB external 测试、10 s、250 Hz、单导联、相同的
2000 组 AFDB 条件、相同评价代码和种子 42/123/2026。不得为不同模型单独挑选更有利的
条件或评价样本。

## 1. 上传补丁后检查

```bash
cd /home/chenpei/af_pinn_gen_research
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

python3 -m py_compile \
  src/af_pinn_gen/baselines/ecgsyn_af.py \
  src/af_pinn_gen/baselines/wgan_gp.py \
  src/af_pinn_gen/train_wgan_gp.py \
  src/af_pinn_gen/generate_wgan_gp.py \
  scripts/generate_ecgsyn.py \
  scripts/run_wgan_comparison.py \
  scripts/evaluate_comparison_baselines.py

pytest -q tests/test_comparison_baselines.py
```

## 2. 先运行无需训练的 AF-ECGSYN

```bash
python3 -u scripts/evaluate_comparison_baselines.py \
  --baselines ecgsyn \
  --condition-root runs/paper_v5_3_curriculum/rpeak_offset_full \
  --seeds 42 123 2026 \
  --maximum 2000 \
  --device cuda \
  --skip-existing \
  2>&1 | tee runs/comparison_ecgsyn.log
```

## 3. WGAN-GP 冒烟测试

```bash
python3 -u -m af_pinn_gen.train_wgan_gp \
  --config configs/comparison_wgan_gp.yaml \
  --set output_dir=runs/comparison_baselines/wgan_gp_smoke \
  --set train.epochs=1 \
  --set train.batch_size=4 \
  --set train.validation_samples=16 \
  --set train.validation_batch_size=4 \
  --device cuda
```

确认产生 `best.pt`、`latest.pt`、`metrics.csv` 且损失均为有限值后再运行正式实验。

## 4. WGAN-GP 三种子正式训练

```bash
mkdir -p runs/comparison_baselines/wgan_gp

nohup python3 -u scripts/run_wgan_comparison.py \
  --seeds 42 123 2026 \
  --epochs 50 \
  --device cuda \
  --skip-completed \
  > runs/comparison_baselines/wgan_gp/train_all.log 2>&1 &

echo $! > runs/comparison_baselines/wgan_gp/train_all.pid
tail -f runs/comparison_baselines/wgan_gp/train_all.log
```

## 5. 统一生成和外部评价

```bash
nohup python3 -u scripts/evaluate_comparison_baselines.py \
  --baselines ecgsyn wgan_gp \
  --condition-root runs/paper_v5_3_curriculum/rpeak_offset_full \
  --seeds 42 123 2026 \
  --maximum 2000 \
  --device cuda \
  --skip-existing \
  > runs/comparison_baselines/evaluate_all.log 2>&1 &

echo $! > runs/comparison_baselines/evaluate_all.pid
tail -f runs/comparison_baselines/evaluate_all.log
```

输出：

```text
runs/comparison_baselines/summary_per_seed.csv
runs/comparison_baselines/summary_mean_ci95.csv
```

## 6. TSTR

质量评价通过后，再分别对 ECGSYN 和 WGAN-GP 的三个生成种子运行与 V5.3 完全相同的
`run_tstr_multiseed.py`。不要先根据 AFDB 测试结果挑选最好的一个种子，否则会产生选择
偏差。真实基线在汇总时只能计算一次，不能把相同的真实分类实验重复计为 9 次。

论文主表至少报告：MMD、Fréchet、density、coverage、HR/RR-CV/f-wave Wasserstein、
RMSSD、pNN50、lag-1、节律 density/coverage、条件 MAE/相关系数、最近邻复制比例，以及
低真实数据下的 TSTR Macro-F1/AUROC 增益。
