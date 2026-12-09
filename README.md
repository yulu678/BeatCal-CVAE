# BeatCal-CVAE

**Beatwise Hard-Calibrated Conditional VAE for Physiologically Controllable Atrial Fibrillation ECG Synthesis**

## 1. Overview

BeatCal-CVAE is a conditional variational autoencoder for the physiologically controllable synthesis of single-lead atrial fibrillation (AF) electrocardiograms (ECGs). It generates 10-second ECG segments at 250 Hz (2,500 samples) from latent variables and physiological conditions, without requiring an input ECG during generation.

The method combines beatwise rhythm innovations, explicit RR-interval calibration, and dynamic rhythm supervision. Rather than relying solely on implicit conditioning, it calibrates RR statistics toward the target heart rate (HR) and RR coefficient of variation (RR-CV). The calibrated RR sequence determines ventricular activation timing for structured waveform synthesis.

This repository provides the model implementation, data preparation tools, training and evaluation scripts, baseline workflows, ablation studies, and selected experimental summaries.

## 2. Model Architecture

The physiological conditioning vector comprises five quantities:

| CSV field | Physiological condition |
| --- | --- |
| `mean_hr` | Mean heart rate (bpm) |
| `rr_cv` | RR coefficient of variation |
| `fwave_hz` | Dominant fibrillatory-wave frequency (Hz) |
| `amplitude_mv` | ECG amplitude (mV) |
| `noise_mv` | Noise level (mV) |

The V5.3 curriculum and RR-calibration YAML configurations specify 32-dimensional morphology and 16-dimensional rhythm latents, five conditioning dimensions, hidden width 256, depth 6, three f-wave components and at most 48 candidate rhythm intervals. The 48 candidates are not the number of complete intervals in every 10-second window. The framework combines morphology and rhythm latent representations, beatwise rhythm innovations, window-aware RR calibration, dynamic supervision of successive intervals, and structured synthesis of ventricular morphology (QRS/T), fibrillatory waves, baseline variation, and noise. RR calibration operates before waveform synthesis. The model implementations are located in [`src/af_pinn_gen/models/`](src/af_pinn_gen/models/), with loss functions in [`src/af_pinn_gen/losses.py`](src/af_pinn_gen/losses.py).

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
├── rr_fix_manifest.json          # RR target correction provenance
├── dynamic_comparison_manifest.json # Historical comparison provenance
├── requirements.txt
├── requirements_external_baselines.txt
├── pyproject.toml
└── README.md
```

The runtime directories `data/` and `runs/` are created locally during data preparation and experimentation. They are not distributed in this source-code snapshot. Archived outputs under `results/` are not a substitute for the runtime `runs/` directory expected by existing scripts.

## 4. Installation

### 4.1 Recorded server environment

The following environment was inspected on the research server on December 9, 2026. It documents the currently available environment.

| Component | Recorded configuration |
| --- | --- |
| Operating system | Linux |
| Python | 3.10.20 |
| PyTorch | 2.3.1+cu121 |
| CUDA version reported by PyTorch | 12.1 |
| CUDA available | Yes |
| GPU hardware available | 2 × NVIDIA GeForce RTX 4090 (24 GB VRAM each) |
| NVIDIA driver | 595.112.07 |
| CUDA version reported by `nvidia-smi` | 13.2 (driver-supported version, not the PyTorch build version) |

### 4.2 Installation

Run the following commands from the repository root. A CUDA-enabled PyTorch installation and a compatible GPU are recommended; the original instructions recommend at least 12 GB of GPU memory. Use a PyTorch 2.3.1 CUDA 12.1 build to match the recorded server environment, and verify the installed dependencies against the project requirements.

```bash
conda create -n beatcal python=3.10.20 -y
conda activate beatcal
python -m pip install --upgrade pip
# Install a CUDA 12.1 build of PyTorch 2.3.1 using the official PyTorch instructions.
python -m pip install -e ".[dev]"
```

Alternatively, on Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

The core dependencies are listed in `requirements.txt` and `pyproject.toml`. They specify minimum versions rather than an exact lockfile. In particular, the declared requirement is `torch>=2.2`, so a generic installation does not enforce PyTorch 2.3.1. See the [PyTorch previous versions installation guide](https://pytorch.org/get-started/previous-versions/) for the matching CUDA build. For external baseline dependencies, inspect `requirements_external_baselines.txt` and `scripts/setup_external_baselines.sh` before running the corresponding experiments. Some external models may require separate environments or upstream source code not included in this snapshot.

## 5. Datasets and Preprocessing

### 5.1 Datasets

The original experimental protocol specifies the following dataset roles:

| Dataset | Original sampling rate | Role | Local directory |
| --- | ---: | --- | --- |
| [Long-Term AF Database (LTAFDB)](https://physionet.org/content/ltafdb/1.0.0/) | 128 Hz | Generator training and internal validation/test | `data/raw/ltafdb` |
| [MIT-BIH Atrial Fibrillation Database (AFDB)](https://physionet.org/content/afdb/1.0.0/) | 250 Hz | External AF generation evaluation | `data/raw/afdb` |
| [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/) | 300 Hz | Downstream AF/Normal classification and augmentation | `data/raw/cinc2017` |

Raw and processed ECG recordings are not redistributed with the repository. Obtain the data from the official providers, comply with their terms, and cite the original dataset publications.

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

Inspect the generated `manifest.json` files under `data/processed/` to verify recording and window counts and the absence of overlap between record-level partitions.

### 5.4 RR dynamic supervision targets

The V5 protocol adds RMSSD, pNN50, RR lag-1, successive-RR-difference standard deviation and valid-RR-count targets. The historical target filenames were `rhythm_targets.npy` and `rhythm_target_names.npy`. The later supplementary runner explicitly requires `rhythm_targets_v2.npy` and `rhythm_target_names_v2.npy` for the training and validation splits. Do not rename historical files to satisfy this requirement: the current target schema must be generated by compatible code.

The documented preparation command is:

```bash
python scripts/prepare_rhythm_targets.py \
  --root data/processed/ltafdb --splits train val test
```

Verify the actual outputs and schema using the current `prepare_rhythm_targets.py` and `signal_features.py` before starting the corrected experiments.

## 6. Model Training

Run the commands below from the repository root in the activated Python environment. They use separate `runs/reproduction/` directories to avoid replacing archived research outputs. Inspect configuration paths, check available GPUs with `nvidia-smi`, and ensure sufficient storage before launching training. A dry-run prints commands without training.

### 6.1 Training configuration

The supplied `configs/paper_v5_3_curriculum.yaml` and `configs/beatcal_rr_calibration_ablation.yaml` share the following defaults:

| Parameter | Value |
| --- | --- |
| Training dataset | Processed LTAFDB |
| ECG duration / sampling rate | 10 s / 250 Hz |
| Morphology / rhythm latent dimensions | 32 / 16 |
| Hidden width / configured depth | 256 / 6 |
| Candidate rhythm intervals | 48 |
| Rhythm mode | `beatwise_rpeak_offset_calibrated_integrated` |
| Maximum epochs | 30 |
| Training batch size | 16 |
| Learning rate | 5e-5 |
| Weight decay | 1e-4 |
| Gradient clipping | 5.0 |
| Automatic mixed precision | Enabled |
| Checkpoint selection start epoch | 10 |
| Early-stopping patience | 15 |
| Generation batch size | 32 |
| Default generation sample count | 2,000 |

The curriculum configuration assigns the four dynamic loss weights as RMSSD 0.10, pNN50 0.05, lag-1 0.20 and successive-RR-difference standard deviation 0.10.

### 6.2 Prerequisite: matched V4 initialization

The curriculum and both paired/supplementary launchers require the following same-seed V4 checkpoints:

```text
runs/paper_ablations/full/seed_42/best.pt
runs/paper_ablations/full/seed_123/best.pt
runs/paper_ablations/full/seed_2026/best.pt
```

These checkpoints are not included in the source snapshot. Restore verified checkpoints or reproduce the historical V4 full-model runs using the following launcher commands:

```bash
python scripts/run_ablation.py --dry-run --device cuda
python scripts/run_ablation.py --seeds 42 123 2026 --device cuda --skip-completed
```

The second command launches the historical multi-arm experiment suite, not just the full model. Check that the historical code/configuration is compatible with the intended V4 checkpoints before using it.

### 6.3 V5.3 curriculum and dynamic-supervision comparison

The curriculum launcher fine-tunes both `rpeak_offset_full` and `rpeak_offset_no_dynamic_loss` from the V4 checkpoint with the same seed. The no-dynamic arm sets the four dynamic loss weights to zero. The two arms share the remaining configuration and initialization protocol.

```bash
python scripts/run_v5_3_curriculum.py \
  --config configs/paper_v5_3_curriculum.yaml \
  --runs-root runs/reproduction/v5_3_curriculum \
  --experiments rpeak_offset_full rpeak_offset_no_dynamic_loss \
  --seeds 42 123 2026 --epochs 30 --device cuda --dry-run
```

After checking the printed commands and preparing the current rhythm targets and matched V4 weights, remove `--dry-run` to train. In a new output directory this launches six training jobs sequentially. The launcher automatically resumes from an incomplete run's `latest.pt` if present; keep separate directories for different code and target versions. `--skip-completed` is available for completed runs.

Evaluate the resulting models using the documented V5.3 evaluator:

```bash
python scripts/evaluate_v5_3.py \
  --runs-root runs/reproduction/v5_3_curriculum \
  --experiments rpeak_offset_full rpeak_offset_no_dynamic_loss \
  --seeds 42 123 2026 \
  --afdb-root data/processed/afdb \
  --ltafdb-root data/processed/ltafdb \
  --num-samples 2000 --device cuda
```

The archive `paper_v5_3_curriculum_rrfixed` indicates a later experiment, but the exact command and source snapshot for that historical run are not established by the supplied curriculum launcher alone.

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

The two inspected V5.3 YAML configurations define the following condition ranges (configuration limits, not clinical recommendations):

| Field | Configured range |
| --- | --- |
| `mean_hr` | 35–220 bpm |
| `rr_cv` | 0–0.60 |
| `fwave_hz` | 3–12 Hz |
| `amplitude_mv` | 0.05–5 mV |
| `noise_mv` | 0–0.50 mV |

Prepare `my_conditions.csv` with the following header, followed by rows of valid numerical target conditions:

```csv
mean_hr,rr_cv,fwave_hz,amplitude_mv,noise_mv
```

```bash
afpinn-generate --checkpoint "$CHECKPOINT" \
  --output runs/generation/generated_custom.npz \
  --conditions my_conditions.csv
```

The original generation workflow stores ECG waveforms and component/state information for analysis. Inspect `python -m af_pinn_gen.generate --help` to confirm the options and valid conditioning ranges for the selected checkpoint.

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

An earlier independent external-model comparison included AF-ECGSYN, Pulse2Pulse GAN, SSSD-ECG and the proposed CVAE-PINN/BeatCal-CVAE. The historical `plain_cvae`, `no_pinn`, `no_rr_calibration`, `no_fwave` and no-dynamic variants are ablations in that protocol. The in-house conditional WGAN-GP was a separate development comparison in that earlier protocol.

The documented comparison protocol uses LTAFDB for training, AFDB external for evaluation, 10-second single-lead ECGs at 250 Hz, 2,000 matched AFDB conditions and seeds 42, 123 and 2026. Use the same evaluation implementation across methods.

AF-ECGSYN can be generated without neural training:

```bash
mkdir -p runs/baselines
python scripts/generate_ecgsyn.py \
  --output runs/baselines/ecgsyn_af.npz --num-samples 2000
```

The historical matched-condition ECGSYN evaluation uses the following interface (the referenced condition files must exist):

```bash
python scripts/evaluate_comparison_baselines.py \
  --baselines ecgsyn \
  --condition-root runs/paper_v5_3_curriculum/rpeak_offset_full \
  --seeds 42 123 2026 --maximum 2000 --device cuda
```

Other comparison entry points in the source tree include `scripts/run_lightweight_comparisons.py`, `scripts/run_external_paper_comparison.py` and `scripts/run_server_lite_suite.py`. Do not redistribute third-party code or weights without checking their licenses.

## 10. Ablation Studies

### 10.1 Dynamic supervision

Use Section 6.3 for the paired V5.3 curriculum comparison. It disables `loss.rhythm_rmssd`, `loss.rhythm_pnn50`, `loss.rhythm_lag1` and `loss.rhythm_delta_std` together while retaining the same-seed initialization. A separate later comparison script is present at `scripts/compare_beatcal_dynamic_ablation.py`.

### 10.2 RR hard calibration

`configs/beatcal_rr_calibration_ablation.yaml` and `scripts/run_beatcal_rr_calibration_ablation.py` define a paired final-architecture comparison between `full` (`model.rr_hard_calibration=true`) and `no_rr_hard_calibration` (`false`). The runner requires current adjacency-preserving train/validation targets and matched V4 initialization. It records hashes of the configuration, initialization weights, targets and relevant source files and rejects incompatible resumes.

The default seed list in this launcher is only `42`. The following example explicitly requests the three seeds used by the broader experimental protocol.

```bash
python scripts/run_beatcal_rr_calibration_ablation.py \
  --variants full no_rr_hard_calibration \
  --seeds 42 123 2026 --epochs 30 --num-samples 2000 \
  --runs-root runs/reproduction/rr_calibration \
  --device cuda --dry-run
```

Before training, select an available physical GPU based on `nvidia-smi`. For example, **only if GPU 0 is available**:

```bash
export CUDA_VISIBLE_DEVICES=0
python scripts/run_beatcal_rr_calibration_ablation.py \
  --variants full no_rr_hard_calibration \
  --seeds 42 123 2026 --epochs 30 --num-samples 2000 \
  --runs-root runs/reproduction/rr_calibration \
  --device cuda --stages train evaluate
```

The launcher calls `evaluate_v5_3.py` for the evaluation stage without reusing its historical evaluation caches via `--skip-existing`. For verified completed runs, `--skip-completed` is supported; for incomplete runs, `--resume` requires matching manifests and existing checkpoints. Do not change seeds, configuration or target schema within an existing experiment directory.

### 10.3 Supplementary experiment suite

The controller `workspace/projects/beatcal-review-experiments/server_suite.py` supports five variants:

| Variant | Controller configuration |
| --- | --- |
| `full_legacy` | Historical time-grid loss definition |
| `full_beat_cv` | Beat-uniform loss definition |
| `fixed_only` | Fixed-only variant (implemented by the supplementary runtime) |
| `learned_only` | Learned-only variant (implemented by the supplementary runtime) |
| `no_dynamic` | Four dynamic rhythm loss weights set to zero |

The controller defaults to the first four variants; `no_dynamic` is opt-in. Its `all` stage performs training and generation, not complete metric evaluation.

Required companion files in the same directory: `base_config.yaml`, `review_runtime.py`, `train_entry.py`, and `server_generate.py`. Preflight requires matched V4 checkpoints, the current version-2 rhythm targets, at least 10 GiB free disk, CUDA, exactly one explicitly selected numeric GPU index, and at least 4 GiB free GPU memory on that GPU.

After checking `nvidia-smi`, select an available GPU (0 is only an example):

```bash
export CUDA_VISIBLE_DEVICES=0
python workspace/projects/beatcal-review-experiments/server_suite.py \
  --project-root "$PWD" --output runs/reproduction/review_suite \
  --stage preflight --seeds 42 123 2026
```

If preflight passes and the necessary companion files are verified, the corresponding training/generation example is:

```bash
python workspace/projects/beatcal-review-experiments/server_suite.py \
  --project-root "$PWD" --output runs/reproduction/review_suite \
  --stage all --seeds 42 123 2026 \
  --variants full_legacy full_beat_cv fixed_only learned_only \
  --epochs 30 --number 2000 --batch-size 16 --device cuda
```

Use only the seeds and variants required by the intended experiment. The script stores configuration and data/source hashes and generates matched conditions for all selected variants. It also requests `train` and `non_grid` generation modes for the two full variants and creates an `iid_random` comparison from `full_legacy`. The downstream evaluation/aggregation scripts and historical result manifests have not been inspected, so this is a controller-level reproduction example rather than the complete manuscript supplement protocol.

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

This is an interface example, not the full manuscript protocol. The earlier paper workflow uses 4,000 generated AF samples for its V4 downstream experiment.

## 12. Experimental Results

Selected outputs were copied from the research workspace into `results/`. The earlier V5.3 paper package includes V4/V5.3 comparisons, dynamic-supervision ablations, downstream classification tables and waveform/rhythm figures. Later RR-corrected and supplementary results are archived separately where summary files were available.

The earlier packaging workflow used the output directory `runs/final_paper_package/`; the release snapshot archives selected tables and figures under `results/final_paper_package/`.

The older package also describes V5.4.1b as a supplementary morphology sensitivity experiment, not the main three-generator-seed V5.3 model.

Candidate archived result directories (where present in the staged snapshot) include `results/paper_v5_3_curriculum_rrfixed/`, `results/beatcal_dynamic_comparison_rrfixed/`, `results/beatcal_rr_calibration_ablation_20261102/` and `results/beatcal_review_supplement_20261103/`. Nested results, run manifests and checkpoints may be absent. The following values are reported in the manuscript (not newly computed from the archived files in this repository).

### 12.1 Selected manuscript results

| Evaluation | Metric | Reported result |
| --- | --- | ---: |
| AFDB-matched conditions | HR MAE (bpm) | 1.819 ± 0.406 |
| AFDB-matched conditions | RR-CV MAE | 0.030 ± 0.009 |
| AFDB-matched conditions | Dominant f-wave frequency MAE (Hz) | 0.012 ± 0.005 |
| AFDB-matched conditions | Joint three-target attainment at the reference tolerances | 84.5% |
| Rhythm dynamics | RMSSD Wasserstein distance (ms) | 15.451 ± 9.456 |
| Rhythm dynamics | Seven-dimensional rhythm coverage | 0.925 ± 0.018 |
| CinC2017, 10% real training data | Real-data baseline macro-F1 | 0.799 |
| CinC2017, 10% real training data | BeatCal-CVAE augmentation macro-F1 | 0.848 ± 0.005 |
| CinC2017, 10% real training data | Paired macro-F1 gain over real-AF oversampling | 0.018 ± 0.005 |

These values follow the manuscript's specified evaluation protocols and are not interchangeable with results from alternative ablation or sensitivity-analysis settings. The downstream results describe augmentation under the fixed record split and AFDB-conditioned synthesis protocol; the observed mean ranking does not establish statistically significant superiority over every competing generator.

## 13. Reproducibility

The documented multi-seed experiments use random seeds `42`, `123` and `2026`. For downstream statistics, the earlier packaging protocol treats the three classifier seeds as the units for real-only baselines; generator-dependent results are first averaged across classifier seeds within each generator seed, then aggregated across generator seeds. Paired differences are computed within matching classifier seeds before generator-level aggregation.

The `tests/` directory contains model, configuration, calibration, rhythm evaluation and baseline tests. After installing the required test dependencies, a possible focused check is:

```bash
python -m pytest tests/test_config.py tests/test_model.py tests/test_beatcal_no_rr_calibration.py
```

The supplementary experiment launcher and prerequisites are documented in Section 10.3. Consult the latest run manifests and source hashes when reproducing these experiments.

Exact historical checkpoint provenance, record-level split manifests, software versions used in every run, external baseline dependencies, and the mapping of archived results to manuscript tables remain to be fully documented. A clean-environment reproduction has not yet been verified for this source-code snapshot.

## 14. Citation

If you use this work, please cite the associated manuscript:

*Beatwise Hard-Calibrated Conditional VAE for Physiologically Controllable Atrial Fibrillation ECG Synthesis.*

Yulu Chang, Yonghong Xu, Quansheng Xu, Xianyou Zeng, and Ruxue Bai. Manuscript, 2026.

Publication details and DOI will be added when available.

## 15. License

No open-source license has been specified for this repository. Third-party components and datasets remain subject to their respective terms. No permission to redistribute or reuse the authors’ code beyond applicable law is granted by this README alone.
