---
license: cc-by-nc-sa-4.0
tags:
  - medical-image-segmentation
  - 3d
  - nnunet
  - mamba
  - ct
  - mri
library_name: pytorch
pipeline_tag: image-segmentation
---

# TRIAGE: Dice-risk-guided window selection for efficient inference with frozen 3D medical image segmenters

Weights for **TRIAGE** (Test-time Risk-Informed Allocation via Greedy Evaluation). TRIAGE makes an unmodified, already trained 3D segmenter (nnU-Net v2 3d_fullres, U-Mamba-Bot, MONAI SegResNet) cheaper at test time: a small whole-volume scout network estimates per voxel, in units of mean Dice, what the heavy model could still gain, and the heavy model runs only on the sliding windows (and mirrored passes) whose expected gain pays for their cost. On 13 dataset-model pairs over BraTS 2023, AMOS, TotalSegmentator, KiTS23, MSD Pancreas and MSD Liver it uses 1 to 13 % of the heavy model's default passes; on the seven organ and brain-tumour pairs it stays within 0.5 Dice points of the heavy model with eight-fold test-time mirroring.

Code: https://github.com/Atharva-Rege/TRIAGE

## Files

| Path | Contents |
|---|---|
| `scout/<ds>/best.pt` | scout checkpoint (5.5 M parameters, tri-orientation Mamba-2), one per dataset: `amos`, `brats`, `kits`, `pancreas`, `totalseg`, `liver` |
| `scout/<ds>/temperature.json` | temperature $T$ fitted on the validation split (`{"T": ..., "nll_before": ..., "nll_after": ...}`) |
| `scout/<ds>/norm.json` | CT intensity normalisation of the scout's training split (CT datasets; `{"p005", "p995", "mean", "std"}`) |
| `locks/lock.json`, `locks/*.json` | locked operating points $(\tau,\kappa,\beta,\lambda)$ with SHA-256 hashes of configuration, fit outputs and analysis plan (`v12*.json`: freely placed windows; `grid_*.json`: heavy-grid fallback) |
| `fit/<ds>/...` | validation fit outputs that the locks hash (`fit/`, `fit12/`, `fit13/`, `sim/` per heavy model) |
| `heavy/<ds>/<model>/` | heavy models (`nnunet_3d_fullres`, `umamba_bot`, `segresnet` on AMOS): `plans.json`, `dataset.json`, `fold_0/checkpoint_final.pth`; one fold, fold 0 = the code's train / validation split |
| `SHA256SUMS` | SHA-256 of every file |

## Usage

```bash
hf download HF_USER/TRIAGE --local-dir hf_weights
git clone https://github.com/Atharva-Rege/TRIAGE.git && cd TRIAGE && pip install -e .
python tools/check_release.py ../hf_weights
# your own scans (operating point per pair: configs/release_points.yaml)
python -m triage.infer --weights ../hf_weights --dataset amos --heavy nnunet_3d_fullres --input scans/ --output pred/ --device cuda:0
# or reproduce the paper's test runs: place the files as described in the repository README ("Pretrained Weights"), prepare the data, then e.g.
scout predict-scout --ds amos
python -m triage.test12 test amos nnunet_3d_fullres
scout evaluate --ds amos --tags triage_nnunet_3d_fullres_v12
```

`triage.infer` reads the operating point from the lock without its hash checks; the paper's test runners verify the lock hashes before running. The heavy models need their own environments (nnU-Net v2, U-Mamba, MONAI); see the repository README.

## Intended use and limitations

Research use only; not a medical device and not for clinical decisions. The main study is descriptive (the selection rule was finalised after test results had been seen); on lesion datasets the confidence intervals are wide and small separate lesions can be missed; one of three pre-specified transfer tests (AMOS configuration on TotalSegmentator) failed. The datasets keep their own licenses and terms of use.

## Citation

```bibtex
@article{rege2026triage,
  title   = {TRIAGE: Dice-risk-guided window selection for efficient inference with frozen 3D medical image segmenters},
  author  = {Rege, Atharva Atul and Sakthieswaran, Akhil and Mittal, Vanshika and M, Vani and Rajan, Jeny},
  journal = {Computer Methods and Programs in Biomedicine},
  note    = {Under review},
  year    = {2026}
}
```
