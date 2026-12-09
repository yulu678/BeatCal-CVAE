# BeatCal-CVAE

**Beatwise Hard-Calibrated Conditional VAE for Physiologically Controllable Atrial Fibrillation ECG Synthesis**

## 1. Overview

BeatCal-CVAE is a conditional variational autoencoder for the physiologically controllable synthesis of single-lead atrial fibrillation (AF) electrocardiograms (ECGs). It generates 10-second ECG segments at 250 Hz (2,500 samples) from latent variables and physiological conditions, without requiring an input ECG during generation.

The method combines beatwise rhythm innovations, explicit RR-interval calibration, and dynamic rhythm supervision. Rather than relying solely on implicit conditioning, it calibrates RR statistics toward the target heart rate (HR) and RR coefficient of variation (RR-CV). The calibrated RR sequence determines ventricular activation timing for structured waveform synthesis.

This repository provides the model implementation, data preparation tools, training and evaluation scripts, baseline workflows, ablation studies, and selected experimental summaries.

**Release status:** Research code in preparation. The V5.3 curriculum model is the main model identified in the earlier paper packaging document. The precise manuscript configuration and checkpoint for the subsequent RR-corrected experiments remain to be verified before public release. Commands below distinguish documented workflows from examples requiring a verified checkpoint or configuration.

## 2. Model Architecture

The physiological conditioning vector comprises five quantities:

| CSV field | Physiological condition |
| --- | --- |
| `mean_hr` | Mean heart rate (bpm) |
| `rr_cv` | RR coefficient of variation |
| `fwave_hz` | Dominant fibrillatory-wave frequency (Hz) |
| `amplitude_mv` | ECG amplitude (mV) |
| `noise_mv` | Noise level (mV) |

The framework combines morphology and rhythm latent representations, beatwise rhythm innovations, window-aware RR calibration, dynamic supervision of successive intervals, and structured synthesis of ventricular morphology (QRS/T), fibrillatory waves, baseline variation, and noise. RR calibration operates before waveform synthesis. The model implementations are located in [`src/af_pinn_gen/models/`](src/af_pinn_gen/models/), with loss functions in [`src/af_pinn_gen/losses.py`](src/af_pinn_gen/losses.py).

<!-- Insert the verified final manuscript architecture figure using a relative image path. -->

## 3. Repository Structure

```text
BeatCal-CVAE/
├── configs/                      # Model and experiment configurations
├── scripts/                      # Data preparation, training and evaluation
├── src/af_pinn_gen/
│   ├── models/                   # Encoder, generator and CVAE
│   ├── data/                     # Preprocessing and physiological features
│   ├── baselines/                # Baseline implementations
│   ├── external_baselines/       # External baseline interfaces
│   ├── lite_baselines/           # Lightweight baseline implementations
│   ├── losses.py
│   ├── train.py
│   ├── generate.py
│   ├── evaluate.py
│   └── train_tstr.py
├── tests/                        # Model and regression tests
├── workspace/projects/
│   └── beatcal-review-experiments/ # Supplementary experiment scripts
├── results/                      # Selected archived outputs
├── PAPER_EXPERIMENTS.md           # Earlier V4 experiment protocol
├── COMPARISON_EXPERIMENTS.md      # Baseline experiment instructions
├── FINAL_PAPER_PACKAGE.md         # Earlier V5.3 result packaging workflow
├── requirements.txt
├── requirements_external_baselines.txt
├── pyproject.toml
└── README.md
```

The runtime directories `data/` and `runs/` are created locally during data preparation and experimentation. They are not distributed in this source-code snapshot. Archived outputs under `results/` are not a substitute for the runtime `runs/` directory expected by existing scripts.

## 4. Installation

Run the following commands from the repository root. Python 3.10 is the version used in the original setup instructions. A CUDA-enabled PyTorch installation and a compatible GPU are recommended; the original instructions recommend at least 12 GB of GPU memory. Exact PyTorch and CUDA versions for the final runs should be recorded before release.

```bash
conda create -n beatcal python=3.10 -y
conda activate beatcal
python -m pip install --upgrade pip
python -m pip install -e .
```

Alternatively, on Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

The core dependencies are listed in `requirements.txt` and `pyproject.toml`. For external baseline dependencies, inspect `requirements_external_baselines.txt` and `scripts/setup_external_baselines.sh` before running the corresponding experiments. Some external models may require separate environments or upstream source code not included in this snapshot.

## 5. Datasets and Preprocessing

### 5.1 Datasets

The original experimental protocol specifies the following dataset roles:

| Dataset | Original sampling rate | Role | Local directory |
| --- | ---: | --- | --- |
| [Long-Term AF Database (LTAFDB)](https://physionet.org/content/ltafdb/1.0.0/) | 128 Hz | Generator training and internal validation/test | `data/raw/ltafdb` |
| [MIT-BIH Atrial Fibrillation Database (AFDB)](https://physionet.org/content/afdb/1.0.0/) | 250 Hz | External AF generation evaluation | `data/raw/afdb` |
| [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/) | 300 Hz | Downstream AF/Normal classification and augmentation | `data/raw/cinc2017` |

Raw and processed ECG recordings are not redistributed with the repository. Obtain the data from the official providers, comply with their terms, and cite the original dataset publications. The original protocol assigns AFDB to external evaluation rather than generator training; verify that the final experiment manifests and manuscript use the same partitioning and model-selection protocol.

### 5.2 Download

```bash
python scripts/download_data.py all
python scripts/check_raw_data.py --root data/raw
```

Individual datasets can also be downloaded using the arguments `ltafdb`, `afdb`, or `cinc2017` in place of `all`.

### 5.3 Preprocessing

ECGs are resampled to 250 Hz and segmented into 10-second windows using fixed millivolt scaling. LTAFDB is split by recording before segmentation, and AFDB is assigned to the external partition under the original preprocessing protocol. AF/AFL annotations are used to select rhythm segments in the annotated AF databases. QRS annotations are preferred where available; fibrillatory-wave pseudo-supervision is derived after QRS suppression. The preprocessing extracts the five physiological conditions without per-window z-score normalization.

First perform a small preprocessing smoke test:

```bash
python -m af_pinn_gen.data.preprocess \
  --dataset ltafdb \
  --raw data/raw/ltafdb \
  --output data/processed_smoke/ltafdb \
  --config configs/preprocess_smoke.yaml

python scripts/check_processed_data.py data/processed_smoke/ltafdb --full
```

After the smoke test passes, run the full preprocessing:

```bash
for dataset in ltafdb afdb cinc2017; do
  afpinn-preprocess --dataset "$dataset" \
    --raw "data/raw/$dataset" \
    --output "data/processed/$dataset" \
    --config configs/preprocess.yaml
done
```

Inspect the generated `manifest.json` files under `data/processed/` to verify recording and window counts and the absence of overlap between record-level partitions. The final release should provide the exact manifests or a non-identifying split specification, where permitted.

## 6. Model Training

The generic training entry point is `afpinn-train` (or `python -m af_pinn_gen.train`). The source tree contains several generations of the model, including exploratory MVP configurations, V4 hard calibration, V5.3 beatwise rhythm modeling, and subsequent morphology experiments.

The main V5.3 curriculum configuration and launcher present in the source tree are:

- `configs/paper_v5_3_curriculum.yaml`
- `scripts/run_v5_3_curriculum.py`

Inspect the supported arguments:

```bash
python -m af_pinn_gen.train --help
python scripts/run_v5_3_curriculum.py --help
```

The earlier packaging workflow uses `runs/paper_v5_3_curriculum/rpeak_offset_full/seed_42/` for its representative generated samples. Later archived experiments include `paper_v5_3_curriculum_rrfixed` and dedicated RR calibration ablations. The original README does not contain their final launch commands or initialization dependencies. Do not substitute the earlier `configs/mvp.yaml` training command for the final BeatCal-CVAE training protocol.

<!-- Before public release: insert the exact final training commands for seeds 42, 123 and 2026, including config overrides, training stages, initialization checkpoints and model-selection criteria. -->

## 7. Conditional ECG Generation

The original README documents three generation modes: empirical condition sampling, a predefined condition grid, and user-specified conditions in CSV format. All require a compatible trained checkpoint. The model weights are not included in this snapshot.

Set the checkpoint variable to the actual verified checkpoint path before running the examples below (Linux shell):

```bash
read -r -p 'Path to the trained checkpoint: ' CHECKPOINT
mkdir -p runs/generation
```

### 7.1 Empirical condition sampling

```bash
afpinn-generate --checkpoint "$CHECKPOINT" \
  --output runs/generation/generated_empirical.npz \
  --num-samples 2000
```

### 7.2 Condition grid

```bash
afpinn-generate --checkpoint "$CHECKPOINT" \
  --output runs/generation/generated_grid.npz \
  --grid --num-samples 2700
```

### 7.3 Custom conditions

Prepare `my_conditions.csv` with the following header, followed by rows of valid numerical target conditions:

```csv
mean_hr,rr_cv,fwave_hz,amplitude_mv,noise_mv
```

```bash
afpinn-generate --checkpoint "$CHECKPOINT" \
  --output runs/generation/generated_custom.npz \
  --conditions my_conditions.csv
```

The original generation workflow stores ECG waveforms and component/state information for analysis. Inspect `python -m af_pinn_gen.generate --help` to confirm the options and valid conditioning ranges for the selected checkpoint. These commands demonstrate the documented interface; the manuscript's exact matched-condition sampling protocol must be verified separately.

## 8. Evaluation Metrics

The evaluation covers complementary dimensions of synthetic ECG quality:

- **Distributional similarity:** MMD, Fréchet feature distance, density, and coverage.
- **Physiological control:** MAE and Pearson correlation between specified and measured physiological features.
- **Rhythm dynamics:** RR distributions, successive RR differences, SDNN, RMSSD, pNN50, sample entropy, and lag-1 autocorrelation.
- **Fibrillatory-wave features:** dominant frequency, in-band power, and spectral entropy.
- **Nearest-neighbor analysis:** a screening tool for potential training-sample replication, not a formal privacy guarantee.

### 8.1 External evaluation

The following uses the generic evaluation interface documented in the original README, with repository-relative paths:

```bash
afpinn-evaluate \
  --generated runs/generation/generated_empirical.npz \
  --real-root data/processed/afdb --split external \
  --train-root data/processed/ltafdb --train-split train \
  --output runs/generation/afdb_metrics.json
```

The formal comparison must use the same condition sampling, feature extraction, sample count and evaluation settings for every method.

### 8.2 Beatwise rhythm evaluation

```bash
python scripts/analyze_rhythm_coverage.py \
  --generated runs/generation/generated_empirical.npz \
  --real-root data/processed/afdb \
  --real-split external \
  --output-dir runs/generation/rhythm_coverage \
  --maximum 2000 --seed 42
```

This is an illustrative adaptation of the documented rhythm analysis command, not a verified final manuscript run. The earlier V5.3 evaluation workflow is implemented in `scripts/evaluate_v5_3.py`.

## 9. Baseline Comparisons

The source tree contains implementations or interfaces for CVAE, WGAN-GP, AF-ECGSYN, Pulse2Pulse and SSSD-ECG. The exact baseline roster and model settings should match the manuscript.

For example, the original README documents the AF-ECGSYN generation command:

```bash
mkdir -p runs/baselines
python scripts/generate_ecgsyn.py \
  --output runs/baselines/ecgsyn_af.npz --num-samples 2000
```

Other comparison workflows are described in [`COMPARISON_EXPERIMENTS.md`](COMPARISON_EXPERIMENTS.md) and implemented in `scripts/run_lightweight_comparisons.py`, `scripts/run_external_paper_comparison.py`, and `scripts/evaluate_comparison_baselines.py`. External model code and weights must be obtained in accordance with upstream licenses. Confirm the dependencies and precise evaluation protocol before running these workflows.

## 10. Ablation Studies

The BeatCal-CVAE-specific ablations examine RR hard calibration and dynamic rhythm supervision. Relevant files include:

| File | Purpose |
| --- | --- |
| `configs/beatcal_rr_calibration_ablation.yaml` | RR-calibration ablation configuration |
| `scripts/run_beatcal_rr_calibration_ablation.py` | RR-calibration ablation launcher |
| `scripts/compare_beatcal_dynamic_ablation.py` | Dynamic-supervision comparison |
| `tests/test_beatcal_no_rr_calibration.py` | RR-calibration regression test |

```bash
python scripts/run_beatcal_rr_calibration_ablation.py --help
python scripts/compare_beatcal_dynamic_ablation.py --help
```

For the earlier V4 ablation protocol, see [`PAPER_EXPERIMENTS.md`](PAPER_EXPERIMENTS.md). Its documented dry-run command is:

```bash
python scripts/run_ablation.py --dry-run --device cuda
```

The V4 experiments (`plain_cvae`, `no_pinn`, `no_rr_calibration`, `no_fwave`, `full`) are historical comparisons and should not be conflated with the subsequent BeatCal-CVAE-specific ablations. Final ablation launch commands and the corresponding archived results require verification before release.

## 11. Downstream Classification Experiments

The downstream evaluation uses the PhysioNet/CinC Challenge 2017 dataset to study AF/Normal classification and the utility of synthetic AF ECGs under limited real-data availability.

| Mode | Training data |
| --- | --- |
| `real` | Real ECGs |
| `synthetic` | Synthetic AF + real Normal ECGs |
| `augmented` | Real ECGs + synthetic AF |
| `real_oversampled` | Real ECGs + repeated real AF samples |
| `low_real` | 10% real training data |
| `low_real_augmented` | 10% real training data + synthetic AF |
| `low_real_oversampled` | 10% real training data + repeated real AF samples |

All modes are evaluated on held-out real records under the documented protocol. The repeated-sampling controls distinguish synthetic augmentation from merely increasing the number of AF samples. The synthetic mode is not an entirely synthetic training set.

The original multi-seed workflow supports the following command, adapted to the example generated archive from Section 7:

```bash
python scripts/run_tstr_multiseed.py \
  --cinc-root data/processed/cinc2017 \
  --generated runs/generation/generated_empirical.npz \
  --output-dir runs/tstr_example \
  --seeds 42 123 2026 --epochs 25 --device cuda
```

This is an interface example, not the full manuscript protocol. The earlier paper workflow uses 4,000 generated AF samples for its V4 downstream experiment; confirm the final sample counts, generator seeds, classifier splits and augmentation settings before reproducing reported results. Report AUROC, macro-F1, sensitivity and specificity according to the verified analysis protocol.

## 12. Experimental Results

Selected outputs were copied from the research workspace into `results/`. The earlier V5.3 paper package includes V4/V5.3 comparisons, dynamic-supervision ablations, downstream classification tables and waveform/rhythm figures. Later RR-corrected and supplementary results are archived separately where summary files were available.

The earlier packaging workflow is described in [`FINAL_PAPER_PACKAGE.md`](FINAL_PAPER_PACKAGE.md). Its output directory was originally `runs/final_paper_package/`; the release snapshot archives selected tables and figures under `results/final_paper_package/`.

The older package also describes V5.4.1b as a supplementary morphology sensitivity experiment, not the main three-generator-seed V5.3 model. Do not combine single-generator-seed sensitivity results with formal multi-seed comparisons as if they shared the same statistical design.

<!-- Insert only the final manuscript-verified tables, figure links and metric values here. The current source material does not identify every final result file. -->

## 13. Reproducibility

The documented multi-seed experiments use random seeds `42`, `123` and `2026`. For downstream statistics, the earlier packaging protocol treats the three classifier seeds as the units for real-only baselines; generator-dependent results are first averaged across classifier seeds within each generator seed, then aggregated across generator seeds. Paired differences are computed within matching classifier seeds before generator-level aggregation.

The `tests/` directory contains model, configuration, calibration, rhythm evaluation and baseline tests. After installing the required test dependencies, a possible focused check is:

```bash
python -m pytest tests/test_config.py tests/test_model.py tests/test_beatcal_no_rr_calibration.py
```

The supplementary experiment launcher is located under `workspace/projects/beatcal-review-experiments/` in the source snapshot. Review its dependencies and machine-specific paths before use.

Before the public release, verify the exact final configuration and checkpoint for each seed, record-level split manifests, software and hardware versions, all training/generation/evaluation commands, external baseline dependencies, and the correspondence between archived results and manuscript tables. A clean-environment reproduction has not yet been verified for this release snapshot.

## 14. Citation

If you use this work, please cite the associated manuscript:

*Beatwise Hard-Calibrated Conditional VAE for Physiologically Controllable Atrial Fibrillation ECG Synthesis.*

<!-- Add author names, publication venue, year, DOI and BibTeX after verification. -->

## 15. License

No open-source license has been selected for this draft repository. A license should be agreed upon by the authors or relevant rights holders before public distribution. Third-party components and datasets remain subject to their respective terms. This repository is intended for research use.
