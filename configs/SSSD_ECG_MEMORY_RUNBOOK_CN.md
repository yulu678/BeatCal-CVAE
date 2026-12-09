# RTX 4090 上的完整 SSSD-ECG：小批量与梯度累积

本补丁保留 36 层、256 通道、S4 state=64、200 步扩散和 2500 点输入。
训练每个 micro-batch 处理 1 条信号，每累积 8 个 micro-batch 后执行一次 Adam 更新。
每次 loss 除以 8，n_iters=100000 仍表示 100000 次优化器更新，共处理 800000 条训练窗口（含重复）。
这是保持有效 batch size 的内存适配，不保证与一次 batch=8 的随机数轨迹或浮点结果逐位相同。
生成 batch size=1。默认只保留滚动 latest.pt，按预定固定训练预算使用最终 checkpoint；不引入验证集早停。

## 上传和检查

将 sssd_ecg_memory_patch_20261012.tar.gz 上传到服务器项目目录后执行：

```bash
cd /home/chenpei/af_pinn_gen_research
tar -czf "sssd_before_memory_patch_$(date +%Y%m%d_%H%M%S).tar.gz" \
  src/af_pinn_gen/external_baselines/sssd_ecg.py \
  configs/external_sssd_ecg.yaml tests/test_external_baselines.py
tar -xzf sssd_ecg_memory_patch_20261012.tar.gz
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python3 -m pytest -q tests/test_external_baselines.py tests/test_sssd_accumulation.py
```

测试使用小型 CPU 网络验证累积梯度与完整批次的更新结果、样本量和更新次数，并测试非有限 loss 和非法批量配置。
它们不验证服务器官方 S4 CUDA 算子的可运行性。

## 正式网络累积梯度测速

以下目录只用于测试。首次执行会从头开始；重复使用同一目录会加载 latest.pt。

```bash
time python3 -u -m af_pinn_gen.external_baselines.sssd_ecg train \
  --config configs/external_sssd_ecg.yaml \
  --set seed=42 \
  --set output_dir=runs/_smoke/sssd_ecg_accum8_check \
  --set train.n_iters=10 \
  --set train.logging_interval=1 \
  --set train.checkpoint_interval=10 \
  --device cuda
```

确认 startup 中 micro_batch_size=1、gradient_accumulation_steps=8、effective_batch_size=8。
每行 iteration 是一次优化器更新，不是一个 micro-batch。
seconds_per_update 不包含 checkpoint 写入，包含数据读取、前后向和参数更新。
采用后几次更新的速度估计每种子训练耗时：seconds_per_update * 100000 / 3600 小时。
峰值 allocated/reserved 由 PyTorch 查询，不依赖 NVML，但不能代表全部 GPU 占用。

同时测试完整 200 步反向扩散。以下波形来自仅训练 10 次更新的测试模型，不用于论文：

```bash
time python3 -u -m af_pinn_gen.external_baselines.sssd_ecg generate \
  --config configs/external_sssd_ecg.yaml \
  --set seed=42 \
  --set output_dir=runs/_smoke/sssd_ecg_accum8_check \
  --num-samples 2 \
  --device cuda
```

## 三种子正式运行

先根据测速评估训练和采样耗时。运行本命令时，先确保没有同目录的其他训练进程。

```bash
mkdir -p runs/external_baselines
nohup python3 -u scripts/run_external_paper_comparison.py \
  --models sssd_ecg \
  --stages train generate evaluate rhythm \
  --seeds 42 123 2026 \
  --runs-root runs/external_baselines \
  --results-root runs/sssd_ecg_comparison_3seed \
  --maximum 2000 \
  --device cuda \
  --skip-existing \
  > runs/sssd_ecg_comparison_3seed.log 2>&1 &
echo "PID=$!"
```

训练、生成和评价按种子串行执行，正式目录不会加载 _smoke 的权重。
仍需单独处理机器已有的 NVML driver/library mismatch；本补丁不修改驱动或安装依赖。
如完整网络的梯度累积仍显存不足，或耗时不可接受，下一步评估官方 Cauchy 加速实现。
支持从 latest.pt 恢复权重、优化器和更新次数，但现有实现不保存 RNG/数据迭代器状态，恢复并非逐位复现连续运行。

## 本地验证边界

补丁提供 CPU 回归测试；打包环境没有 PyTorch，故本地只完成 Python 语法检查。
请按上面的 pytest 和服务器 CUDA 测试确认后再正式运行。
