# Confirmatory external test of TRIAGE on FLARE22 (pre-registration)

Written 2026-11-25 (IST) before any model (scout or heavy) has been run on any FLARE22 volume.
Only the label files were opened (to read the label values and check orientation of liver vs spleen).
This file is not edited after its sha256 is recorded in PLAN.sha256; changes go in a dated "Deviations" section appended at the end.

## 1. Cohort

- Dataset: FLARE22 labelled training set (Ma et al., MICCAI FLARE 2022), all 50 labelled CT volumes, 13 abdominal organs.
  Official release: Zenodo record 7860267 / flare22.grand-challenge.org.
- Copy used: HuggingFace mirror `YongchengYAO/FLARE22-Lite` ("no change to any image or segmentation mask"),
  Images.zip sha256 df7216db5994ff666e9c1fdbe220a473b5bf311caba631b752ee4e80af6853cc,
  Masks.zip sha256 591f863255ce03407b8cb5839e082ec5ef400acd3e4733b5125b83a66f12b1aa (both equal the HF LFS object ids).
  Stored in data/external/flare22/.
- Provenance: per the organisers, the CT images and pancreas labels come from the Medical Segmentation Decathlon and the
  other organ labels from AbdomenCT-1K. Some images may therefore also be in our MSD Pancreas / Liver cohorts, which the
  AMOS models never saw: the AMOS scout and the AMOS nnU-Net / U-Mamba heavies were trained only on AMOS 2022
  (Longgang District hospitals, Shenzhen) training data, and the AMOS operating points were fitted only on AMOS validation data.
  So the cohort is independent of everything the evaluated system was trained or tuned on (different centres, scanners,
  annotation protocol). It is not independent of the MSD Pancreas/Liver heavies, which are not evaluated here.
- Cases: all 50 (FLARE22_Tr_0001 ... FLARE22_Tr_0050). Processing order is a fixed random permutation
  (numpy default_rng(20261125).permutation(50)):
  0044 0038 0020 0007 0028 0043 0022 0050 0040 0013 0014 0033 0039 0018 0019 0003 0037 0030 0036 0032
  0027 0005 0023 0006 0026 0029 0001 0047 0024 0042 0046 0049 0015 0041 0017 0002 0048 0045 0012 0034
  0016 0010 0009 0011 0035 0008 0004 0031 0021 0025.
  If time runs out before the hard stop (2026-11-26 14:00 IST), the analysis for a heavy uses the cases completed for
  BOTH arms of that heavy, which are then a prefix of this random order (a random subset). The number analysed is reported.
  A case that fails technically is reported and excluded (listed as a deviation).

## 2. Label mapping (FLARE22 -> AMOS class index)

| FLARE22 | organ | AMOS |
|---|---|---|
| 1 | liver | 6 |
| 2 | right kidney | 2 |
| 3 | spleen | 1 |
| 4 | pancreas | 10 |
| 5 | aorta | 8 |
| 6 | inferior vena cava | 9 (postcava) |
| 7 | right adrenal gland | 11 |
| 8 | left adrenal gland | 12 |
| 9 | gallbladder | 4 |
| 10 | esophagus | 5 |
| 11 | stomach | 7 |
| 12 | duodenum | 13 |
| 13 | left kidney | 3 |

AMOS classes 14 (bladder) and 15 (prostate/uterus) have no FLARE22 label: predictions of 14/15 are mapped to background
and these two classes are not evaluated. Evaluation is over the 13 mapped classes.

## 3. Systems (all frozen; nothing is fitted, tuned or recalibrated on FLARE22)

- Scout: AMOS Mamba scout runs/amos/scout/best.pt (sha256 70dd1a33...), AMOS temperature T = 1.5213
  (runs/amos/temperature/temperature.json, sha256 6d3286e8...), AMOS CT normalisation data/scout/amos/norm.json (sha256 28225ef1...),
  AMOS scout preprocessing (body crop at -500 HU + 10 voxel margin, resample to 160^3).
- Heavies: AMOS nnU-Net v2 3d_fullres fold 0 (checkpoint_final.pth sha256 53e63e80...) and AMOS U-Mamba-Bot 3d_fullres fold 0
  (checkpoint_final.pth sha256 b85a80e8...).
- Operating points: the locked AMOS TRIAGE points in results/triage/locks/v12.json (sha256 646384e1..., created 2026-10-17;
  the paper's single method): nnU-Net tau 0.5, kappa 10, beta 0, lambda index 6; U-Mamba tau 0.5, kappa 3, beta 0, lambda index 6;
  lambda grids from the AMOS fit_spec.json, floors from AMOS training metas, router risk, phi = 1, k_max 48, step 0.5, pool 2
  (configs/triage.yaml sha256 3201bae1..., unchanged).
  TRIAGE is run with the project's heavy worker (triage/heavy/worker.py, mode "test") exactly as for the AMOS test split.
- Comparator ("heavy TTA"): the heavy model's default inference, nnU-Net predictor at tile step 0.5 with 8-fold mirroring
  (same command as the project's tta1_s0.5 knob, baselines.nnunet.launch predict).
- Optional, descriptive only: heavy without mirroring at step 0.5 (tta0_s0.5), if time allows.

## 4. Endpoint and hypothesis

- Per-volume endpoint: mean Dice over the 13 mapped classes, project convention (class Dice 1 if both prediction and label
  are empty, 0 if exactly one is empty).
- Paired difference per volume x_i = Dice(TRIAGE) - Dice(heavy TTA).
- H1-ext (per heavy): mean(x) > -0.005 (non-inferiority margin 0.5 Dice points).
  Test: one-sided paired bootstrap, 5000 resamples of volumes, numpy default_rng(0) (the project's triage.test.bootstrap),
  p = (1 + #{bootstrap means <= -0.005}) / 5001; 95 % percentile CI of the mean difference.
  Holm adjustment over the two heavies (nnU-Net, U-Mamba); H1-ext holds for a heavy if its Holm-adjusted p < 0.025.
- Secondary (descriptive): median per-volume difference; heavy passes per volume (TRIAGE: windows + 7 x mirrored windows;
  heavy TTA: grid windows x 8); seconds per volume and the ratio of median seconds (heavy TTA / TRIAGE).
  Seconds: in-memory timing with the project's timing runners on GPU 0 (triage/timing/runners/nnunet.py with tta=1 step 0.5;
  triage/timing/runners/triage.py at the locked point, plus the scout stage time measured in the scout step),
  one warm-up volume, one repeat, image already read from disk. GPU 0 is shared with another user, so timings are flagged shared.
  If time is short, timing uses the first 20 cases of the random order.
- Sanity checks (not endpoints): orientation/overlay on 2-3 cases (heavy TTA mean organ Dice should be plausible); poor heavy
  TTA Dice is reported as domain shift, which affects both arms equally.

## 5. Reporting

results/external/flare22/: per_volume.csv (case, method, mean Dice, per-class Dice, passes, seconds), summary.json
(mean diff, 95 % CI, one-sided p, Holm p, median diff, passes, ratio of median seconds), README.md.
All results are reported whether H1-ext passes or fails.

## Deviations (appended after the sha256 was recorded; the first 6290 bytes of this file are the registered plan)

### 2026-11-25 04:30 IST - D1: input orientation harmonised to AMOS (LAS) before the scout
Found at the scout sanity check, before any heavy model, TRIAGE run or heavy TTA had been run on FLARE22.
All 50 FLARE22 volumes are stored RAS; all 300 AMOS volumes (train/val/test) are stored LAS. The AMOS heavies read images with
nnU-Net's NibabelIOWithReorient and are unaffected, but the scout reads voxels in stored order, so on the as-stored FLARE22
volumes it saw a left-right mirrored body (first 4 cases: scout mean Dice 0.19-0.25, spleen/kidneys/gallbladder 0). This is an
input-format mismatch, not a property of the method, so every FLARE22 image and mapped label was reoriented losslessly to LAS
(nibabel as_reoriented: flip of the first voxel axis with matching affine update; no resampling, world coordinates and voxel
values unchanged; checked bit-identical after the flip). All runs (scout, TRIAGE, heavy TTA, evaluation) use these LAS files
(data/external/flare22/las/). The rule is label-free ("reorient to the orientation of the scout's training data") and uses
nothing fitted on FLARE22. After the fix the scout's mean Dice on the first 3 cases is 0.76-0.84. The discarded as-stored scout
outputs are kept in data/external/flare22/scout_RAS_asstored_discarded/.
