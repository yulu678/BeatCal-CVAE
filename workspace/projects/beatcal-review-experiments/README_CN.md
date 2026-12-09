# BeatCal-CVAE补充实验包（2026-11-03）

本包只新增`workspace/projects/beatcal-review-experiments/`，不覆盖`src/`、旧检查点或论文。用户确认服务器仍为`/home/chenpei/af_pinn_gen_research`、环境仍为`af_pinn`。当前聊天没有服务器执行连接，因此只把本地确实运行的评价称为完成；服务器真实训练需执行以下命令。

## 已在本地完成

六个生成模型的seed 42各2000条、AFDB真实参考2000条，共14000条；每组预先均匀随机抽250条做独立自动DWT描记。实际结果在压缩包的`workspace/artifacts/beatcal-review-experiments/local_seed42/`。先看`RESULTS_CN.md`与`key_results.csv`。

覆盖三组RR有效上界、两个峰检测器、完整特征/中位数填补、七维/移除样本熵、有效RR数0/5/10/15分层；心房代理使用两种QRS插值范围、2/4/8秒Welch窗、谱宽、谱熵、集中度和分段主频变化。另保存QRS/QT、面积、R/T幅值、时序及QRS—RR关联。

自动描记不是专家标注；逐搏记录不当作独立生成器重复。与原论文相比，这次参考抽样和不可定义样本熵的处理有明确变化，不能把新seed 42指标替换原三种子均值。原论文和图片没有改动。结果并不都支持扩大模型主张：频谱集中和形态时宽差异如实保留。

## 对应意见与实验设计

| 意见 | 本包提供的内容 | 状态 |
|---|---|---|
| M1 | 同校准IID随机创新；仅固定投影、仅学习创新重新训练 | 代码已测；服务器真实实验待运行 |
| M2 | 初次校准及5次反馈的逐样本误差，分层均值/95分位/最大误差 | 代码已测；需模型权重 |
| M3 | 原时间网格损失 vs 有效RR集合逐搏损失，相同初始化重新训练 | 小型合成流程通过；真实训练待运行 |
| M4 | QRS/QT、面积、R/T及RR关联，记录描记有效率 | seed 42已实际运行 |
| M5 | 频谱形状、估计窗/QRS抑制敏感性、独立分量对比；非网格频率生成 | 现有档案部分已运行；新非网格生成待服务器 |
| M6 | 条件从LTAFDB训练分布采样后重新生成，与匹配AFDB条件分开 | 待服务器 |
| M7 | 原三种子配对区间在上一版已完成 | 本包不冒充新增子集/分类器实验 |
| M8 | RR范围、检测器、缺失填补、特征与间期数敏感性 | seed 42已实际运行 |
| M9 | 潜变量交换、验证集后验KL分项/维度方差 | 诊断流程通过；正式权重待服务器 |
| M10 | 一致性项参数梯度、参数量、训练时间及带追踪生成时间/显存 | 诊断流程通过；真实值待服务器 |

`full_legacy`保留原损失和两条创新分支；`full_beat_cv`只替换节律条件损失：对完整RR集合计算均值倒数（Hz）及CV，保留原权重0.05和启用进度。HR项至少需1个间期、CV至少需2个，分别在有效样本内平均；方差稳定常数为1e-8。

`fixed_only`绕过学习创新，保留固定投影；`learned_only`关闭固定投影的贡献，保留学习创新；其余网络、校准和损失沿用原配置。固定投影模型的先验RR映射本身不可训练，不能因为动态损失仍存在，就称其获得了同等节律学习能力。

`iid_random`为无独立节律训练的统计基线：使用同种子完整模型的波形合成器，将预先生成的48维独立正态创新交给同一个校准器。它是共享合成器的随机节律对照，不冒充重新训练的结构消融。四个训练变体默认每个种子最多30轮，同一初始化来源`runs/paper_ablations/full/seed_<seed>/best.pt`。动态监督移除组`no_dynamic`为可选额外复跑，不自动替换既有证据。

## 服务器安装与检查

把`BeatCal_Review_Experiments_20261103.zip`上传到原项目目录，然后执行：

```bash
cd /home/chenpei/af_pinn_gen_research
conda activate af_pinn
python -m zipfile -e BeatCal_Review_Experiments_20261103.zip .
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg

python workspace/projects/beatcal-review-experiments/test_review.py --project-root "$PWD"
python workspace/projects/beatcal-review-experiments/server_suite.py \
  --project-root "$PWD" --seeds 42 --stage preflight
```

默认只让进程看到物理GPU 0。预检要求所选卡至少空闲4 GiB，估计原batch 16模型使用约1—3 GiB，并检查初始化与真实数据文件。正式流程不把CUDA失败改成CPU训练。正式环境与已存在的原代码保持不变，运行时钩子只在当前Python进程内生效。

先运行seed 42，确认一整套日志和结果后再扩展其他种子：

```bash
mkdir -p runs/beatcal_review_supplement_20261103
nohup python -u workspace/projects/beatcal-review-experiments/server_suite.py \
  --project-root "$PWD" --stage all --seeds 42 \
  > runs/beatcal_review_supplement_20261103/suite_seed42.log 2>&1 &
echo $! > runs/beatcal_review_supplement_20261103/suite_seed42.pid
tail -f runs/beatcal_review_supplement_20261103/suite_seed42.log
```

控制台显示子任务命令，训练详细进度在各变体`seed_42/train.log`。上面的总流程包括训练、匹配条件生成，以及完整模型的训练域条件、非网格频率生成和潜变量/梯度诊断；不自动运行下面耗时较长的CPU波形描记。

seed 42完成后，运行另外两个种子：

```bash
nohup python -u workspace/projects/beatcal-review-experiments/server_suite.py \
  --project-root "$PWD" --stage all --seeds 123 2026 \
  > runs/beatcal_review_supplement_20261103/suite_seed123_2026.log 2>&1 &
echo $! > runs/beatcal_review_supplement_20261103/suite_seed123_2026.pid
```

每组都有配置、初始化/源码/数据哈希及完成标记；不匹配的续跑会停止。已完成训练跳过，未完成且有`latest.pt`时续训。原始`af_pinn_gen.generate`不知道这些进程内分支开关，不能用它直接生成本包消融模型；必须使用本包生成入口。

## 独立CPU审计环境与三种子评价

NeuroKit2及其依赖安装到新环境，保留原`af_pinn`：

```bash
python -m venv workspace/envs/beatcal-review-audit
workspace/envs/beatcal-review-audit/bin/python -m pip install \
  -r workspace/projects/beatcal-review-experiments/requirements_audit.txt

mkdir -p runs/beatcal_review_supplement_20261103/evaluation
CUDA_VISIBLE_DEVICES="" nohup workspace/envs/beatcal-review-audit/bin/python -u \
  workspace/projects/beatcal-review-experiments/server_evaluate.py \
  --project-root "$PWD" --seeds 42 123 2026 --workers 2 \
  > runs/beatcal_review_supplement_20261103/evaluation/audit.log 2>&1 &
echo $! > runs/beatcal_review_supplement_20261103/evaluation/audit.pid
tail -f runs/beatcal_review_supplement_20261103/evaluation/audit.log
```

评价会查找已生成变体和原五个基线对应种子的档案，缺少的基线不伪造。`matched`、`train`、`non_grid`三种协议分别保存；统计基线只有`matched`。每组自动形态描记默认250条，可在执行前统一指定`--delineation-windows 2000`测全部窗口。不能看过结果再按模型挑选不同样本数。

最后汇总（不需要GPU）：

```bash
CUDA_VISIBLE_DEVICES="" workspace/envs/beatcal-review-audit/bin/python \
  workspace/projects/beatcal-review-experiments/summarize_server.py \
  --runs runs/beatcal_review_supplement_20261103
```

`review_mean_ci95.csv`按生成器种子汇总，不按窗口或心搏计算模型置信区间。训练域条件生成和外部无条件基线仍应结合原训练域、适配协议解读；不因重采样一次就声称所有比较完全等价。梯度诊断采用FP32、eval模式、验证集后验均值；它不是混合精度训练全过程的逐步梯度测量。生成计时包含校准追踪及主机复制开销，不能当作关闭诊断后的纯推理吞吐量。

## 回传文件

优先回传`review_per_seed.csv`、`review_mean_ci95.csv`、`calibration_stage_summary.csv`；并保留每个种子的`review_manifest.json`、`effective_config.yaml`、`training_complete.json`、`posterior_dimensions.csv`、`latent_exchange.csv`、`consistency_gradients.csv`及`generation_*.json`。

每个评价目录的`measurement_validity.csv`、`feature_distances.csv`、`coverage_sensitivity.csv`、`atrial_spectra_per_window.csv`和`qrs_rr_coupling.csv`支持解释失败率与敏感性。完整波形和训练权重继续留服务器，不必全部回传。

仅需打包回传统计和配置时执行：

```bash
python workspace/projects/beatcal-review-experiments/collect_results.py \
  --project-root "$PWD" --runs runs/beatcal_review_supplement_20261103 \
  --output BeatCal_Review_Returned_Results_20261103.zip
```

正式数据下的独立训练子集分类器、多分类器增强和真实专家形态标注未在本包中伪装完成。
