# Cross-dataset confirmatory test: TotalSeg-locked TRIAGE on the AMOS test split (pre-registration)

Written 2026-11-25 (IST) before any model (scout or heavy) has been run for this test on any AMOS test volume.
Only image headers and label files were opened (orientation codes, label values and per-class voxel counts).
The in-domain AMOS models have been run on these volumes before (AMOS in-domain test); no TotalSeg model ever has.
This file is not edited after its sha256 is recorded in PLAN.sha256; changes go in a dated "Deviations" section appended at the end.
Pattern: same as the FLARE22 test (results/external/flare22/PLAN.md), with the differences stated here.

## 1. Cohort

- Dataset: AMOS 2022 CT (Ji et al. 2022; Longgang District hospitals, Shenzhen), index data/index/amos.json (CT only, ids <= 500).
- Split: the project's AMOS TEST split, splits/amos.json "test" (100 CT cases, sha256 1f0b4381...cbd4d) = the official AMOS validation
  cases with CT ids (scout.data.splits.make_split_lists: source "validation"). All 100 are eligible (each has >= 10 mapped classes).
- Independence: the TotalSeg scout, the TotalSeg nnU-Net / U-Mamba heavies and the TotalSeg operating points were trained / fitted only on
  TotalSegmentator (University Hospital Basel) train / val data. AMOS is from a different centre, scanners and annotation protocol.
- Processing order: fixed random permutation of the 100 sorted ids, numpy default_rng(20261127).permutation(100) (amos_ prefix omitted):
  0368 0333 0377 0289 0257 0339 0087 0325 0372 0385 0365 0208 0258 0309 0323 0085 0364 0233 0304 0191 0070 0278 0073 0123 0316
  0313 0194 0357 0292 0117 0029 0120 0219 0022 0206 0290 0308 0108 0293 0250 0287 0283 0061 0326 0202 0200 0280 0013 0106 0155
  0342 0051 0346 0140 0311 0207 0223 0032 0167 0244 0373 0328 0157 0363 0174 0056 0041 0008 0176 0238 0018 0112 0409 0128 0034
  0318 0310 0334 0352 0218 0204 0228 0189 0344 0284 0203 0090 0247 0040 0397 0150 0216 0144 0399 0356 0255 0063 0286 0132 0136.
  If time runs out before the hard stop (no model job starts after 2026-11-26 20:00 IST), the analysis for a heavy uses the cases completed
  for BOTH arms of that heavy, a prefix of this random order. The number analysed is reported. A case that fails technically is reported
  and excluded (listed as a deviation).

## 2. Label mapping (reverse of results/external/amos2totalseg/PLAN.md; evaluation in the common space = AMOS class index)

Reference: AMOS labels 1-7, 10-14 kept; 8 (aorta), 9 (postcava), 15 (prostate/uterus) -> background, not evaluated.
Predictions of the TotalSeg models are mapped to the common space:

| TotalSeg prediction | organ | common (AMOS) |
|---|---|---|
| 1 | spleen | 1 |
| 2 | kidney_right | 2 |
| 3 | kidney_left | 3 |
| 4 | gallbladder | 4 |
| 5 | liver | 6 |
| 6 | stomach | 7 |
| 7 | pancreas | 10 |
| 8 | adrenal_gland_right | 11 |
| 9 | adrenal_gland_left | 12 |
| 15 | esophagus | 5 |
| 19 | duodenum | 13 |
| 21 | urinary_bladder | 14 |
| 23 | kidney_cyst_left | 3 (merged into left kidney) |
| 24 | kidney_cyst_right | 2 (merged into right kidney) |

All other TotalSeg predictions (lungs, trachea, thyroid, small bowel, colon, prostate) -> background. Prostate is excluded because AMOS 15
is prostate/uterus. Evaluated classes: the 12 shared organs. For the heavy worker's internal (non-endpoint) Dice rows, the reference is also
written in TotalSeg indices (AMOS 1-7, 10-14 -> TotalSeg 1, 2, 3, 4, 15, 5, 6, 7, 8, 9, 19, 21).

## 3. Orientation (decided now, before any model run; same rule as FLARE22 deviation D1)

All 100 AMOS test volumes are stored LAS; all TotalSeg volumes (the TotalSeg scout's training data) are stored RAS. The scout reads voxels
as stored, so every AMOS image and mapped label is reoriented losslessly to RAS (nibabel as_reoriented: flip of the first voxel axis with
matching affine update; no resampling; int16 values unchanged, the AMOS scl_inter is applied and the result stored with slope 1, inter 0).
All runs and the evaluation use these files (data/external/totalseg2amos/). The heavies read with nnU-Net NibabelIOWithReorient.

## 4. Systems (all frozen; nothing is fitted, tuned or recalibrated on AMOS)

- Scout: TotalSeg Mamba scout runs/totalseg/scout/best.pt (sha256 0407c3f8...), TotalSeg temperature T = 1.4078
  (runs/totalseg/temperature/temperature.json, sha256 514127f2...), TotalSeg CT normalisation data/scout/totalseg/norm.json
  (sha256 66647519...), TotalSeg scout preprocessing (body crop at -500 HU + 10 voxel margin, resample to 160^3).
- Heavies: TotalSeg nnU-Net v2 3d_fullres fold 0 (checkpoint_final.pth sha256 ef65bbad...) and TotalSeg U-Mamba-Bot 3d_fullres fold 0
  (sha256 f5639845...).
- Operating points: the locked TotalSeg v1.2 points, results/triage/locks/v12_totalseg_nnunet_3d_fullres.json (sha256 3a52918e...,
  created 2026-10-20 17:32:38): tau 0.25, kappa 1, beta 0.5, lambda index 6; results/triage/locks/v12_totalseg_umamba_bot.json
  (sha256 6bb2a04f..., created 2026-10-20 17:42:38): tau 0.25, kappa 0.3, beta 0.5, lambda index 6; lambda grids from the TotalSeg
  fit_spec.json, floors from TotalSeg training metas, router risk, phi = 1, k_max 48, step 0.5, pool 2 (configs/triage.yaml unchanged).
  TRIAGE runs with the project's heavy worker (mode "test").
- Comparator ("heavy TTA"): nnU-Net predictor of the heavy at tile step 0.5 with 8-fold mirroring (tta1_s0.5).
- No wall-clock timing for this test (GPU 0 is shared); passes are reported.

## 5. Endpoint and hypothesis

Identical to results/external/amos2totalseg/PLAN.md section 5: per-volume mean Dice over the mapped classes present in the reference
(>= 1 voxel); false positives on absent classes not in the primary endpoint, reported separately; secondary (a) >= 1 mL classes,
(b) project convention over all 12 classes, per-class Dice, scout-alone Dice (worker K = 0 row, over present classes, TotalSeg-index
Dice), passes. H1-ext per heavy: mean(TRIAGE - heavy TTA) > -0.005, one-sided paired bootstrap, 5000 resamples, default_rng(0);
Holm over nnU-Net and U-Mamba of this test; pass if Holm p < 0.025.

## 6. Reporting

results/external/totalseg2amos/: per_volume.csv, summary.json, README.md. Code: triage/external_cross.py (test "totalseg2amos").
All results are reported whether H1-ext passes or fails.
