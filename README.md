<h1 align="center"><strong>TRIAGE: Dice-risk-guided window selection for efficient inference with frozen 3D medical image segmenters</strong></h1>

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-CMPB%20(under%20review)-b31b1b?style=for-the-badge)](#-news)
[![Data](https://img.shields.io/badge/Data-BraTS%202023%20%7C%20AMOS%20%7C%20TotalSegmentator%20%7C%20KiTS23%20%7C%20MSD-4c9a2a?style=for-the-badge)](#-data)
[![Code License](https://img.shields.io/badge/Code-Apache--2.0-blue?style=for-the-badge)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-lightgrey?style=for-the-badge)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<h3>
<a href="#-pretrained-weights">🤗 Weights</a> |
<a href="#-method">🧠 Method</a> |
<a href="#-results">🏆 Results</a> |
<a href="#-inference">⚡ Inference</a> |
<a href="#-training">🏋 Training</a>
</h3>

Atharva Atul Rege, Akhil Sakthieswaran, Vanshika Mittal, Vani M, Jeny Rajan

Department of Computer Science and Engineering, National Institute of Technology Karnataka, Surathkal, India

</div>

## 🔥 News

- **Dec 2026**: code release (scout, TRIAGE fitting and locking, heavy-model runners for nnU-Net v2, U-Mamba and SegResNet, evaluation and timing).

## Overview

Official code for **TRIAGE** (Test-time Risk-Informed Allocation via Greedy Evaluation), a test-time procedure that makes an unmodified, already trained 3D segmenter cheaper to run.

- **Task**: 3D CT and MRI segmentation with a frozen sliding-window segmenter (nnU-Net v2 3d_fullres, U-Mamba-Bot, MONAI SegResNet), whose default inference (step 0.5 with all eight mirrored versions of every window, *full mirroring*) costs up to thousands of network passes per volume.
- **Idea**: a small whole-volume scout network estimates, per voxel and in units of mean Dice, what the heavy model could still gain; the heavy model runs only where that gain pays for its cost.
- **Method**: temperature-scaled scout posterior, first-order Dice-weighted Bayes risk, greedy window placement with one price per heavy pass, selective mirroring at the same price, trust-weighted fusion; up to four parameters fitted on validation data and hash-locked before testing.
- **Result**: on 13 dataset-model pairs over six public datasets, on the seven organ and brain-tumour pairs TRIAGE is non-inferior to full mirroring (margin 0.5 Dice points) with 1 to 13 % of its passes. It suits large multi-organ scans; **for lesions, the crop cascade with mirroring (`triage/crop.py`) is preferable**, because TRIAGE misses small liver tumours.

<p align="center">
  <img src="assets/method_overview.png" alt="TRIAGE overview" width="95%">
</p>
<p align="center"><em>Fig. 1. Overview of TRIAGE. (A) Light stage, once per volume: the scout's temperature-scaled posterior gives the Dice risk, which selects windows with trust profiles. (B) Heavy stage: the frozen heavy model runs once per chosen window, mirrored only where its own residual risk pays for the seven extra passes; its output is blended with the scout posterior. (C) Up to four parameters are fitted on validation data and locked.</em></p>

## 📖 Contents

- [🔥 News](#-news)
- [Overview](#overview)
- [🧠 Method](#-method)
- [🏆 Results](#-results)
- [⛏ Installation](#-installation)
- [🧩 Pretrained Weights](#-pretrained-weights)
- [🗃 Data](#-data)
- [⚡ Inference](#-inference)
- [📊 Evaluation](#-evaluation)
- [🏋 Training](#-training)
- [🧪 Tests](#-tests)
- [🗂 Repository Structure](#-repository-structure)
- [⚠ Limitations](#-limitations)
- [📚 Acknowledgments](#-acknowledgments)
- [📨 Contact](#-contact)
- [📜 License](#-license)

## 🧠 Method

A test volume is processed in six steps; one *pass* is one run of the heavy model on one window under one flip.

1. **Scout and temperature.** A 5.5 M-parameter U-shaped scout (three convolutional levels, two tri-orientation Mamba-2 levels; `scout/models/`) sees the whole field of view at $160^3$ voxels. Its logits are divided by one temperature $T$ fitted on validation cross-entropy (`scout/train/temperature.py`), giving the posterior $p$.
2. **Dice-weighted risk.** Correcting a voxel of true class $b$ labelled $a$ raises mean Dice by $\delta(a,b)=(\omega_a+\omega_b)/K$ with $\omega_c=1/(2n_c)$ and $\omega_0=0$, where $n_c$ is the scout's class size floored at the 5th percentile of training class sizes. The per-voxel risk of keeping the scout label $\hat c(v)$ is
   $$r(v)=\sum_{b\neq\hat c(v)}p_b(v)\,\delta(\hat c(v),b)$$
   (`triage/gain.py`; nested BraTS regions use the per-region error probability).
3. **Greedy window selection with a price.** Each window carries a separable Tukey trust profile $\rho_w$ (taper $\tau$). Windows are added greedily by their marginal noisy-OR coverage gain $g(s)=\sum_v\rho_s(v)R(v)$ of the residual risk $R$, until the best gain falls below the price $\lambda$ (at most $k_{\max}=48$ windows; `triage/place.py`, `triage/heavy/v13.py`). Every price selects a prefix of one greedy order.
4. **Selective mirroring.** After the identity pass on a window, the heavy model's own residual Dice risk $G_w$ in that window decides whether to run the seven mirrored passes: mirror iff $\kappa\,G_w\ge7\lambda$ (`triage/heavy/worker.py`).
5. **Fusion.** Heavy and scout probabilities are blended, $\pi=(\sum_w\rho_w q_w+\beta p)/(\sum_w\rho_w+\beta)$, in the heavy model's preprocessed space; labels are exported with the heavy model's own resampling, ported to the GPU (`triage/fuse.py`, `triage/heavy/gpu_pre.py`).
6. **Fitting and locking.** $(\tau,\kappa,\beta,\lambda)$ are fitted per pair on the validation split with the real heavy model (`triage/fit.py`). The v1.2 selection rule (`triage/fit12.py`) takes, per $(\tau,\kappa,\beta)$, the largest price whose present-class Dice is at most 0.1 points below full mirroring, with no extra false positives on absent classes, and stays so at every smaller price; the qualifying point with the fewest passes is locked. If no freely placed setting qualifies, the same rule is applied to the heavy model's own step-0.5 grid windows (heavy-grid fallback, `triage/grid12.py`, `triage/fit13.py`). Lock files store the operating point and SHA-256 hashes of the configuration, fit outputs and analysis plan (`PLAN.md`); the test runners refuse to run if any of them changed.

## 🏆 Results

Test results at the locked operating points (paper, Table "Test results at the locked operating points"). Difference: TRIAGE minus full mirroring (step 0.5, eight flips) in mean-Dice points (one point = 0.01 Dice), with bootstrap 95 % CI over volumes. Passes: mean heavy-model passes per volume. $^\S$ heavy-grid fallback.

<div align="center">

| Dataset | Heavy model | TRIAGE − full mirroring [95 % CI] | Passes TRIAGE / full mirroring | Fewer passes |
|---|---|:---:|:---:|:---:|
| BraTS 2023 | nnU-Net | −0.13 [−0.19, −0.07] | 1.9 / 59 | 31× |
| BraTS 2023 | U-Mamba | +0.32 [−0.10, +0.91] | 2.0 / 59 | 29× |
| AMOS | nnU-Net | −0.03 [−0.34, +0.28] | 61 / 2082 | 34× |
| AMOS | U-Mamba | −0.18 [−0.46, +0.11] | 43 / 2082 | 49× |
| AMOS | SegResNet | −0.21 [−0.47, +0.06] | 5.7 / 496 | 88× |
| TotalSegmentator | nnU-Net | +0.23 [−0.00, +0.49] | 53 / 396 | 7× |
| TotalSegmentator | U-Mamba | −0.07 [−0.28, +0.15] | 15 / 396 | 26× |
| KiTS23 | nnU-Net | −0.42 [−1.68, +0.83] | 68 / 3096 | 45× |
| KiTS23 | U-Mamba$^\S$ | +0.55 [−1.13, +2.26] | 18 / 3096 | 176× |
| MSD Pancreas | nnU-Net | −1.06 [−2.30, +0.13] | 93 / 687 | 7× |
| MSD Pancreas | U-Mamba$^\S$ | −1.52 [−3.21, −0.26] | 34 / 687 | 20× |
| MSD Liver | nnU-Net$^\S$ | +0.47 [−1.00, +2.45] | 29 / 3001 | 105× |
| MSD Liver | U-Mamba | +1.19 [−1.86, +5.16] | 4.5 / 3001 | 674× |

</div>

**Cheaper settings of the same heavy models**, compared with full mirroring by the same non-inferiority test (margin 0.5 points; settings other than TRIAGE: post hoc):

<div align="center">

| Setting | Organ and brain-tumour pairs that met it (of 7) | Lesion pairs that met it (of 6) | Passes, AMOS with nnU-Net |
|---|:---:|:---:|:---:|
| No mirroring | 3 | 0 | 260 |
| Step 0.8, no mirroring | 2 | 0 | 94 |
| Step 1.0, mirroring | 2 | 0 | 487 |
| Crop cascade, no mirroring | 3 | 1 | 71 |
| Crop cascade, mirroring | 7 | 4 | 570 |
| **TRIAGE** | 7 | 0 | 61 |

</div>

**How to read these results.** The main study is descriptive, because the selection rule and the heavy-grid fallback were finalised after test results had been seen. On the seven organ and brain-tumour pairs, the mirrored crop cascade needs 2.6 to 35 times as many passes as TRIAGE. On the six lesion pairs non-inferiority of TRIAGE was not shown; on MSD Liver with U-Mamba it detected 68 % of the tumours against 86 % for full mirroring.

**Transfer.** Two of three pre-specified transfer tests met the criterion (AMOS configuration on FLARE22, TotalSegmentator configuration on AMOS). **The AMOS configuration on the TotalSegmentator test split did not** (−0.50 [−1.91, +0.70] points with nnU-Net, −0.61 [−1.92, +0.48] with U-Mamba); the losses were concentrated in a few scans that show only part of the body.

**Time.** Speed-ups are smaller than pass reductions, because preprocessing still runs on the whole volume. On AMOS with nnU-Net, the median validation scan took 9.8 s, against 84.9 s with full and 17.3 s with no mirroring in the same pipeline. These scans are larger than the test scans; adjusted to test-scan size, TRIAGE is about 1.3 times faster than no mirroring. See the paper for all datasets and for timing with GPU preprocessing.

## ⛏ Installation

```bash
git clone https://github.com/Atharva-Rege/TRIAGE.git
cd TRIAGE
conda create -n triage python=3.10 -y
conda activate triage
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA driver
pip install -r requirements.txt
pip install -e .
```

The scout's Mamba-2 blocks need `mamba-ssm` (>= 2.2) and `causal-conv1d`, which compile CUDA kernels (CUDA toolkit and a C++ compiler required). The code calls each heavy model in its own environment, `envs/<name>/bin/python` inside the repository (`scout`, `nnunet`, `umamba`, `monai`, plus `bratsmetrics` and `kitsmetrics` for the official BraTS and KiTS metrics). `scripts/00_setup.sh` creates all of them as conda prefixes with the versions used for the paper:

```bash
CUDA_HOME=/path/to/cuda TORCH_CUDA_ARCH_LIST=8.9 bash scripts/00_setup.sh
```

- **nnU-Net v2**: `pip install -e third_party/nnUNet` (commit `202f6baa` in the paper; `00_setup.sh` clones it).
- **U-Mamba**: U-Mamba ships its own `nnunetv2` copy; install `third_party/U-Mamba/umamba` with `mamba-ssm==1.2.0.post1`, `causal-conv1d==1.2.0.post2` and torch 2.0.1 in a separate environment.
- **MONAI SegResNet**: `pip install monai==1.3.2` (torch 2.3.1 in the paper).

If you keep your environments elsewhere, symlink them to `envs/<name>`.

## 🧩 Pretrained Weights

> [!NOTE]
> The Hugging Face repository with the pretrained weights is being prepared; this section will be updated with its link. `HF_USER` below stands for that repository's owner.

```bash
pip install -U huggingface_hub
hf download HF_USER/TRIAGE --local-dir hf_weights
```

For inference on your own scans (`triage.infer`, [⚡ Inference](#-inference)) the downloaded folder is used as is:

```text
hf_weights/
├── scout/<ds>/best.pt                 # scout checkpoint, <ds> = amos brats kits pancreas totalseg liver
├── scout/<ds>/temperature.json        # fitted temperature T
├── scout/<ds>/norm.json               # CT intensity normalisation of the scout's training split (CT datasets)
├── locks/v12.json, locks/v12_*.json   # locked operating points, freely placed windows
├── locks/grid_*.json                  # locked operating points, heavy-grid fallback
├── heavy/<ds>/<heavy>/plans.json      # <heavy> = nnunet_3d_fullres umamba_bot
├── heavy/<ds>/<heavy>/dataset.json
├── heavy/<ds>/<heavy>/fold_0/checkpoint_final.pth
└── SHA256SUMS
```

Which lock file and operating point $(\tau,\kappa,\beta,\lambda)$ belongs to which (dataset, heavy model), the price grids, the class-size floors and the paper's test cost per pair are in [`configs/release_points.yaml`](configs/release_points.yaml). Check a download (files, checksums, lock values inside the search grids; checkpoints are only stat-ed unless `--full-hash`):

```bash
python tools/check_release.py hf_weights              # add --full-hash to also hash the checkpoints
```

To reproduce the paper's pipeline instead, place the files as follows:

| Path in `HF_USER/TRIAGE` | Contents | Place at (repository root) |
|---|---|---|
| `scout/<ds>/best.pt` | scout checkpoint per dataset (`amos`, `brats`, `kits`, `pancreas`, `totalseg`, `liver`) | `runs/<ds>/scout/best.pt` |
| `scout/<ds>/temperature.json` | fitted scout temperature $T$ | `runs/<ds>/temperature/temperature.json` |
| `scout/<ds>/norm.json` | CT normalisation of the scout's training split | `data/scout/<ds>/norm.json` |
| `locks/lock.json`, `locks/*.json` | lock files (v1.2 points `v12*.json`, heavy-grid fallback `grid_*.json`) | `results/triage/lock.json`, `results/triage/locks/` |
| `fit/<ds>/...` | the validation fit outputs the locks hash (`fit/`, `fit12/`, `fit13/`, `sim/` per heavy model) | `results/triage/<ds>/` |
| `heavy/<ds>/<model>/` | heavy model: `plans.json`, `dataset.json`, `fold_0/checkpoint_final.pth` | see below |
| `SHA256SUMS` | checksums of every file | |

Heavy-model folders go where nnU-Net expects them (`<model>` = `nnunet_3d_fullres`, `umamba_bot` or `segresnet`):

```text
data/nnunet/results/<DatasetXXX>/nnUNetTrainer__nnUNetPlans__3d_fullres/            <- heavy/<ds>/nnunet_3d_fullres/
data/umamba/results/<DatasetXXX>/nnUNetTrainerUMambaBot__nnUNetPlans__3d_fullres/   <- heavy/<ds>/umamba_bot/
data/monai/results/Dataset501_AMOSCT/SegResNet__nnUNetPlans__3d_fullres/            <- heavy/amos/segresnet/
```

Dataset ids and names (`Dataset501_AMOSCT` ... `Dataset506_Liver`) are in `configs/baselines.yaml`. The heavy models are trained with their authors' recipes (one fold, fold 0 = our train/validation split).

## 🗃 Data

Download the datasets from their official sources and set `TRIAGE_DATA` (default: `<repo>/data/raw`); the dataset configs (`configs/<ds>.yaml`) resolve `${TRIAGE_DATA}` in `data_root`:

```bash
export TRIAGE_DATA=/path/to/datasets
```

```text
$TRIAGE_DATA/
├── amos22/                      # AMOS 2022 (CT cases only are used: id <= 500)
│   ├── dataset.json
│   ├── imagesTr/  labelsTr/
│   └── imagesVa/  labelsVa/
├── brats2023/
│   ├── train.jsonl              # one row per case: patient_id, modalities{t1c,t1n,t2f,t2w}, mask
│   └── ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/
│       └── BraTS-GLI-XXXXX-XXX/BraTS-GLI-XXXXX-XXX-{t1c,t1n,t2f,t2w,seg}.nii.gz
├── kits23/
│   ├── images/case_XXXXX.nii.gz
│   └── segmentations/case_XXXXX.nii.gz
├── msd_pancreas/Task07_Pancreas/{imagesTr,labelsTr}/pancreas_XXX.nii.gz
├── msd_liver/Task03_Liver/{imagesTr,labelsTr}/liver_XXX.nii.gz
└── totalseg_ct/                 # TotalSegmentator v2
    ├── meta.csv
    ├── sXXXX/ct.nii.gz, sXXXX/segmentations/*.nii.gz
    └── labels_organs/sXXXX.nii.gz   # built by: python -m scout.data.totalseg_labels
```

- **Splits**: `splits/<ds>.json` are the fixed train / val / test splits of the paper (seed 0); `splits/{amos,brats}_oof.json` are the scout's out-of-fold folds. `scout make-splits` keeps existing split files.
- **Case index**: `scout index --ds <ds>` writes `data/index/<ds>.json` (absolute paths on your machine; not distributed).
- **Work folders** (created by the code, all relative to the repository): `data/scout/<ds>/` (scout preprocessing, posteriors), `data/{nnunet,umamba,monai}/{raw,preprocessed,results}/` (heavy models), `runs/<ds>/` (scout checkpoints), `results/` (predictions, metrics, fits, locks, timing).
- **Heavy-model inputs**: the heavy runners read nnU-Net-format raw images and preprocessing plans. Build them from the index and splits:

```bash
envs/nnunet/bin/python -m triage.heavy.prepare prepare amos nnunet     # symlinks images into data/nnunet/raw/Dataset501_AMOSCT
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed nnUNet_results=$PWD/data/nnunet/results
envs/nnunet/bin/python -m triage.heavy.launch \
  nnunetv2.experiment_planning.plan_and_preprocess_entrypoints:plan_and_preprocess_entry -d 501 -c 3d_fullres --verify_dataset_integrity
envs/nnunet/bin/python -m triage.heavy.prepare splits amos nnunet      # splits_final.json: fold 0 = our train / val
```

Repeat with `umamba` (and `data/umamba/...`) for U-Mamba. The transfer tests read FLARE22 from `data/external/flare22/raw/{Images,Masks}`; copy the pre-registered plans first: `mkdir -p results/external && cp -r prereg/* results/external/`.

## ⚡ Inference

**On your own scans, with the released weights** (one command; no data index, splits, fit outputs or lock hashes needed). Run it with the scout's environment (`mamba-ssm` >= 2.2, CUDA); the heavy stage runs in the heavy model's environment, taken from `--heavy-python`, `$TRIAGE_HEAVY_PYTHON` or `envs/<nnunet|umamba>/bin/python` if present, else the same python:

```bash
export PYTHONPATH=$PWD      # or: pip install -e .  (console script triage-infer)
# CT (amos kits pancreas totalseg liver): one NIfTI per case, a file or a folder of files (a trailing _0000 is dropped from the case id)
python -m triage.infer --weights hf_weights --dataset amos --heavy nnunet_3d_fullres --input scans/ --output pred/ --device cuda:0
python -m triage.infer --weights hf_weights --dataset kits --heavy umamba_bot --input case_00001.nii.gz --output pred/ --save-windows
# BraTS: a case folder with the four sequences (or a folder of case folders)
triage-infer --weights hf_weights --dataset brats --heavy umamba_bot --input BraTS-GLI-00003-000/ --output pred/
```

- **BraTS input**: `<case>-t1c.nii.gz`, `<case>-t1n.nii.gz`, `<case>-t2f.nii.gz`, `<case>-t2w.nii.gz` (BraTS 2023 naming), or `<case>_0000.nii.gz` ... `_0003.nii.gz` in the order T1C, T1N (native T1), T2F (FLAIR), T2W; co-registered and skull-stripped like BraTS.
- **Output**: `pred/<case>.nii.gz` in the input's geometry (written by the heavy model's own exporter; labels as in `heavy/<ds>/<heavy>/dataset.json`) and `pred/<case>.json` with the lock, family and operating point, the number of windows, mirrored windows and passes (and those of full mirroring), and timings; `--save-windows` adds every window (position, gain, mirrored).
- **What runs**: the operating point of the pair from `configs/release_points.yaml` and its lock file (freely placed windows, v1.2, for 10 pairs; heavy-grid fallback for KiTS23 and Pancreas with U-Mamba and Liver with nnU-Net); the scout with the training-time preprocessing and temperature; the Dice risk with the training-set class-size floors; the greedy windows at the locked price; selective mirroring; fusion with the scout; export. The code is the paper's test runners' (`triage.heavy.infer_worker`). `--no-mirroring-override` sets $\kappa=0$ (no mirrored passes) and is recorded as a deviation.
- **Assumptions**: scans like the training data of that dataset (modality, field of view, CT in HU, orientation as stored); the lock's SHA-256 checks of fit outputs and `PLAN.md` are not run (they guard the paper's test runs). The SegResNet AMOS row is not part of the released inference set.

**Smoke test (GPU)**: one case through the command above, with loose checks (passes, output geometry, label range; with a reference label, the Dice against the paper's value for that case). Per-pair commands and expected values: [`RELEASE_SMOKE_TEST.md`](RELEASE_SMOKE_TEST.md).

```bash
TRIAGE_WEIGHTS=hf_weights TRIAGE_SMOKE_CASE=/path/to/amos_0008.nii.gz TRIAGE_SMOKE_DATASET=amos TRIAGE_SMOKE_HEAVY=nnunet_3d_fullres \
TRIAGE_SMOKE_REFERENCE=/path/to/labels/amos_0008.nii.gz python -m pytest -q -s tests/test_infer_gpu.py
python tools/compare_seg.py pred/amos_0008.nii.gz /path/to/labels/amos_0008.nii.gz --dataset amos   # mean Dice as in the paper
```

**Reproducing the paper's test runs.** TRIAGE on a test split with a locked operating point (here AMOS with nnU-Net; any dataset `amos brats kits pancreas totalseg liver` and heavy model `nnunet_3d_fullres umamba_bot segresnet`), using the released or your own scout, temperature, heavy model, fit outputs and lock files:

```bash
export PYTHONPATH=$PWD
scout predict-scout --ds amos                                   # scout posteriors (train / val / test)
python -m triage.cli light --ds amos --split test               # scout-only segmentation (tag scout_only)
python -m triage.test12 test amos nnunet_3d_fullres             # TRIAGE at the locked v1.2 point -> tag triage_nnunet_3d_fullres_v12
python -m triage.test12 report amos nnunet_3d_fullres           # after `scout evaluate` (below): difference to full mirroring, passes
```

For the three heavy-grid fallback pairs (KiTS23 and Pancreas with U-Mamba, Liver with nnU-Net):

```bash
python -m triage.grid12 test kits umamba_bot                    # tag triage_umamba_bot_grid
python -m triage.grid12 report kits umamba_bot
```

The lock is checked before anything runs (`triage.test12.check12`, `triage.grid12.check`): a changed `configs/triage.yaml`, fit output or `PLAN.md` section aborts the run. Heavy-model work runs in the heavy model's own environment through `triage/heavy/worker.py`.

> [!NOTE]
> The heavy worker waits for a GPU with at least `heavy.min_free_gb` (12 GB, `configs/triage.yaml`; override with `TRIAGE_MIN_FREE_GB`) and keeps `heavy.reserve_gb` free. Pick the GPU with `TRIAGE_GPU=<index>` or `python -m triage.cli --gpu <index> ...`. Peak use depends on the heavy model's patch size; U-Mamba on AMOS needs the most memory. There is no CPU path for the heavy stage.

**Reference settings of the heavy model** (full mirroring and the cheaper settings, for comparison; code and analysis plans call full mirroring "heavy TTA"):

```bash
python -m triage.knobs amos nnunet_3d_fullres test 0 tta1_s0.5 tta0_s0.5 tta0_s0.75 tta0_s1   # <ds> <heavy> <split> <gpu> <settings...>
python -m triage.cli test-report --ds amos                     # registers the settings as tags, e.g. nnunet_3d_fullres_tta0_s0.5
python -m triage.heavy.segresnet default --ds amos             # SegResNet full mirroring on val and test (tag segresnet)
```

nnU-Net with full mirroring is tag `nnunet_3d_fullres`: link `results/triage/amos/knobs/nnunet_3d_fullres/test/tta1_s0.5` to `results/amos/nnunet_3d_fullres/predictions` (U-Mamba with full mirroring is registered as `umamba_bot_tta1_s0.5`).

**Routing baselines and crop cascade** (paper ablations; each router gets TRIAGE's number of windows and mirrored windows per volume):

```bash
python -m triage.extra12 match amos nnunet_3d_fullres entropy   # routers: entropy roi lc fg random -> tag triage_<heavy>_v12_<router>
python -m triage.extra12 ablate amos nnunet_3d_fullres          # kappa in {0, kappa*, inf} x beta in {beta*, 0}
python -m triage.grid_extra match kits umamba_bot entropy       # the same on the heavy-grid fallback pairs
python -m triage.crop run amos nnunet_3d_fullres 0              # scout-box crop cascade, no mirroring (1: with mirroring)
python -m triage.crop report amos nnunet_3d_fullres 0
```

**Transfer tests** (pre-specified; `prereg/`): `python -I scripts/ext_launch.py triage.external <prep|reorient|scout|run|tta|evaluate|report|timing> [heavy]` for FLARE22 and `python -I scripts/ext_launch.py triage.external_cross <amos2totalseg|totalseg2amos> <prep|scout|run|tta|evaluate|report> [heavy]`.

## 📊 Evaluation

```bash
scout evaluate --ds amos --tags scout_only triage_nnunet_3d_fullres_v12 nnunet_3d_fullres   # Dice, NSD (2 mm), HD95 per case and class
bash scripts/40_evaluate.sh amos                                # every finished tag of configs/eval.yaml
python -m triage.lesions kits nnunet_3d_fullres                 # lesion detection (KiTS23, Pancreas, Liver): sensitivity, FP/scan, F1
python -m triage.lesion_attr liver umamba_bot v12               # where TRIAGE's lost lesions lie relative to the windows
python -m scout.eval.hec kits triage_nnunet_3d_fullres_v12      # KiTS23 hierarchical classes (official kits23 code, env kitsmetrics)
```

`scout evaluate` writes `results/<ds>/<tag>/metrics.csv` and `metrics_summary.json`; on BraTS it also runs the official lesion-wise BraTS 2023 metrics (`third_party/BraTS-2023-Metrics`, env `bratsmetrics`). Bootstrap CIs, Wilcoxon and Holm are in `scout/eval/stats.py` and `triage/test.py`.

**Timing** (same pipeline for TRIAGE and the heavy model; GPU timer and peak memory per volume):

```bash
python -m triage.cli --gpu 0 timing --ds amos --methods triage12_nnunet_3d_fullres nnunet_3d_fullres_gpuexport scout_only
python -m triage.timing.flops --kind scout --ds amos --out results/amos/flops_scout.json   # FLOPs per pass (--kind heavy --model-dir <dir> for a heavy model)
```

## 🏋 Training

```bash
export PYTHONPATH=$PWD TRIAGE_DATA=/path/to/datasets
# 1. index, splits, scout preprocessing (160^3 grid, normalisation, class sizes)
scout index --ds amos
scout preprocess --ds amos                     # or: bash scripts/02_splits_and_preprocess.sh amos
# 2. scout (400 epochs; 150 on BraTS) and temperature scaling on validation
scout --gpu 0 train-scout --ds amos            # or: bash scripts/10_train_scout.sh amos --gpu 0
scout --gpu 0 calibrate-temperature --ds amos
scout --gpu 0 predict-scout --ds amos
# 3. heavy model: nnU-Net v2 / U-Mamba 3d_fullres fold 0 on the prepared dataset (see Data), or the released weights;
#    its fold-0 validation predictions must be in <model dir>/fold_0/validation/
python -m triage.cli inventory --ds amos       # checks scout, heavy model, predictions and split agreement
python -m triage.cli sim --ds amos --heavy nnunet_3d_fullres
# 4. fit the operating point on validation with the real heavy model, then v1.2 selection, power, lock
python -m triage.cli fit --ds amos --heavy nnunet_3d_fullres          # or: bash scripts/73_triage_fit.sh amos nnunet_3d_fullres
python -m triage.fit12 amos nnunet_3d_fullres select
python -m triage.fit12 amos nnunet_3d_fullres power
python -m triage.fit12 amos nnunet_3d_fullres lock                    # results/triage/locks/v12_amos_nnunet_3d_fullres.json
# 5. heavy-grid fallback, only where v1.2 has no qualifying point
python -m triage.fit13 kits umamba_bot fit                            # validation rows of the heavy-grid family
python -m triage.grid12 select kits umamba_bot
python -m triage.grid12 lock kits umamba_bot                          # results/triage/locks/grid_kits_umamba_bot.json
python -m triage.grid12 all                                           # or: every pair where v1.2 declines (select, lock, test, evaluate, report)
```

A lock is written once; it refuses to overwrite an existing file. Scout out-of-fold predictions (`python -m triage.cli oof --ds amos --fold <k>`, `scripts/80_scout_oof.sh`) and `triage.cli2` belong to the v2 variant described in `PLAN.md` section 7b.

## 🧪 Tests

```bash
python -m pytest -q -m "not cuda"     # CPU unit tests: geometry, greedy placement, fusion, risk, metrics, splits, inference CLI and release points
python -m pytest -q                   # also the CUDA tests (Mamba-2 scout forward; triage.infer smoke test if TRIAGE_WEIGHTS and TRIAGE_SMOKE_CASE are set)
```

The tests of the CLI, `configs/release_points.yaml`, lock parsing and `tools/check_release.py` (`tests/test_infer.py`) run without PyTorch; the others are skipped when PyTorch is not installed. No data is needed.

## 🗂 Repository Structure

```text
TRIAGE/
├── assets/                 # README figure
├── configs/                # dataset configs, TRIAGE grids and rules (triage*.yaml), released operating points (release_points.yaml), heavy-model registry, eval tags
├── hf/                     # Hugging Face model card
├── prereg/                 # pre-registered plans of the three transfer tests (PLAN.md + recorded SHA-256)
├── scout/                  # scout network and pipeline
│   ├── cli.py              #   `scout` command: index, make-splits, preprocess, train-scout, calibrate-temperature, predict-scout, evaluate
│   ├── data/               #   case index, splits, preprocessing to the 160^3 scout grid, augmentation
│   ├── eval/               #   Dice / NSD / HD95, BraTS lesion-wise and KiTS23 official metrics, bootstrap statistics
│   ├── models/             #   Mamba scout (tri-orientation Mamba-2) and the CNN scout variant
│   └── train/              #   training loop, losses, temperature scaling, scout prediction
├── triage/                 # the method
│   ├── gain.py place.py fuse.py geometry.py sim.py light.py   # risk, greedy windows, fusion, geometry, CPU simulator, scout stage
│   ├── fit.py fit12.py fit13.py grid12.py lock.py             # fitting, v1.2 selection, heavy-grid fallback, locking
│   ├── test.py test12.py fallback12.py extra12.py grid_extra.py crop.py knobs.py   # test runners, routers, crop cascade, heavy settings
│   ├── lesions.py lesion_attr.py robust.py stress.py audit2.py                     # lesion detection and robustness analyses
│   ├── external.py external_cross.py external_segresnet.py                         # pre-specified transfer tests
│   ├── infer.py            #   `python -m triage.infer` / `triage-infer`: inference on new scans with the released weights
│   ├── cli.py cli2.py      #   `python -m triage.cli` (v1/v1.2 pipeline), `triage.cli2` (v2 variant)
│   ├── envs.py             #   heavy-model environment helpers
│   ├── heavy/              #   heavy-model wrappers: nnU-Net / U-Mamba, MONAI SegResNet, GPU preprocessing and export, workers (worker.py, infer_worker.py)
│   └── timing/             #   timing harness and per-method runners
├── scripts/                # shell drivers (setup, preprocessing, scout training, TRIAGE steps, evaluation, timing)
├── tests/                  # unit tests
├── tools/                  # upload_weights.py (Hugging Face upload), check_release.py (weights check), compare_seg.py (Dice vs a reference)
├── PLAN.md                 # analysis-plan sections hashed by the lock files
├── RELEASE_SMOKE_TEST.md   # maintainer check of the released weights on a GPU server
├── pyproject.toml  requirements.txt  LICENSE
```

## ⚠ Limitations

- **Descriptive main study.** The selection rule and the heavy-grid fallback were finalised during development runs that included test-split evaluations; only the three transfer tests were pre-specified, and one of them (AMOS to TotalSegmentator) did not meet the criterion.
- **Lesions.** On KiTS23, Pancreas and Liver the confidence intervals are wide, small separate lesions can fall outside every window (Liver with U-Mamba), and on Pancreas the scout stays over-confident after temperature scaling; the crop cascade with mirroring is preferable there.
- **Small-volume overhead.** Wall-clock speed-ups are smaller than pass reductions because preprocessing and export still run on the whole volume; TRIAGE was slower than the heavy model without mirroring on Pancreas with nnU-Net and on TotalSegmentator, and about as fast on BraTS and KiTS23 with nnU-Net.
- **Single-fold heavy models.** Every heavy model is one fold of one training run; five-fold ensembles were not tested.
- The scout's orientation must match the heavy model's; TRIAGE cannot detect a scout-heavy orientation mismatch.

## 📚 Acknowledgments

We build on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet), [U-Mamba](https://github.com/bowang-lab/U-Mamba), [MONAI](https://github.com/Project-MONAI/MONAI) (SegResNet), and [SegMamba](https://github.com/ge-xing/SegMamba) and [Mamba-2](https://github.com/state-spaces/mamba), whose tri-orientation design and state-space layers the scout uses. We thank the providers of BraTS 2023, AMOS 2022, TotalSegmentator, KiTS23, the Medical Segmentation Decathlon and FLARE22, and the authors of the official BraTS 2023 and KiTS23 evaluation code.

## 📨 Contact

Please open a [GitHub issue](https://github.com/Atharva-Rege/TRIAGE/issues) for questions and bug reports. Corresponding author: Atharva Atul Rege (atharvarege05@gmail.com).

## 📜 License

The code is released under the [Apache-2.0 License](LICENSE). The pretrained weights on Hugging Face are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), because some training data (e.g. KiTS23) are licensed for non-commercial use with share-alike. The datasets and the third-party models keep their own licenses.

> [!IMPORTANT]
> This code and the released weights are for research use only. They are not a medical device and must not be used for clinical diagnosis or treatment decisions.
