# Cross-dataset confirmatory test: AMOS-locked TRIAGE on the TotalSegmentator test split (pre-registration)

Written 2026-11-25 (IST) before any model (scout or heavy) has been run for this test on any TotalSegmentator test volume.
Only image headers and label files were opened (orientation codes, label values and per-class voxel counts).
The in-domain TotalSeg models have been run on these volumes before (TotalSeg in-domain test); no AMOS model ever has.
This file is not edited after its sha256 is recorded in PLAN.sha256; changes go in a dated "Deviations" section appended at the end.
Pattern: same as the FLARE22 test (results/external/flare22/PLAN.md), with the differences stated here.

## 1. Cohort

- Dataset: TotalSegmentator CT (Wasserthal et al. 2023; University Hospital Basel), our 25-class organ subset
  (data/nnunet/raw/Dataset505_TotalSegOrgans/dataset.json, index data/index/totalseg.json).
- Split: the project's TotalSeg TEST split, splits/totalseg.json "test" (89 cases; sha256 31c0de2c...a6149). It is the dataset's official
  split: scout.data.splits.make_split_lists with configs/totalseg.yaml split.official = true takes the cases whose meta.csv split is "test".
- Eligibility (label-only, decided before any model run): a case is included if its reference contains at least one voxel of at least one
  mapped class (section 2). 81 of 89 are eligible; excluded (no mapped organ in the field of view):
  s1406 s1407 s1408 s1409 s1410 s1416 s1417 s1419.
- Independence: the AMOS scout, the AMOS nnU-Net / U-Mamba heavies and the AMOS operating points were trained / fitted only on AMOS 2022
  (Longgang District hospitals, Shenzhen). TotalSegmentator is from Basel (different centre, scanners, annotation protocol, fields of view:
  many scans are whole-body, thorax-only, pelvis-only or limb-including).
- Processing order: fixed random permutation of the 81 sorted eligible ids, numpy default_rng(20261126).permutation(81):
  s0951 s0735 s0119 s1195 s0802 s1121 s1192 s1347 s1355 s0440 s1322 s0423 s1276 s1422 s1119 s1152 s1184 s1249 s1429 s1415
  s1426 s1423 s1377 s0561 s1240 s0470 s1051 s0543 s1053 s1421 s0482 s0505 s1212 s1414 s0230 s0311 s0499 s0994 s1413 s0468
  s1112 s0753 s1411 s0459 s1075 s0040 s0308 s0907 s0291 s1096 s0013 s0029 s0684 s0236 s1176 s1425 s1427 s0295 s0829 s0235
  s0450 s0244 s1412 s1357 s0038 s0441 s1420 s1428 s0933 s0673 s0667 s1418 s1057 s0687 s1094 s1323 s1424 s1248 s1174 s0923 s1386.
  If time runs out before the hard stop (no model job starts after 2026-11-26 20:00 IST), the analysis for a heavy uses the cases completed
  for BOTH arms of that heavy, a prefix of this random order. The number analysed is reported. A case that fails technically is reported
  and excluded (listed as a deviation).

## 2. Label mapping (TotalSeg-505 -> common space = AMOS class index)

| TotalSeg | organ | AMOS |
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
| 21 | urinary_bladder | 14 (bladder) |
| 23 | kidney_cyst_left | 3 (merged into left kidney) |
| 24 | kidney_cyst_right | 2 (merged into right kidney) |

All other TotalSeg labels (lungs 10-14, trachea 16, thyroid 17, small bowel 18, colon 20, prostate 22) -> background, not evaluated.
Prostate is excluded because AMOS class 15 is prostate/uterus. Kidney cysts are merged because AMOS has one class per kidney and no separate cyst class
(cysts appear in 4 of the 89 test references).
AMOS predictions of 8 (aorta), 9 (postcava) and 15 (prostate/uterus), which have no TotalSeg-505 counterpart, are mapped to background.
Evaluated classes: the 12 shared organs (AMOS 1-7, 10-14).

## 3. Orientation (decided now, before any model run; same rule as FLARE22 deviation D1)

All 89 TotalSeg test volumes (and all 1082 train) are stored RAS; all AMOS volumes are stored LAS. The scout reads voxels as stored,
so every image and mapped label is reoriented losslessly to LAS (nibabel as_reoriented: flip of the first voxel axis with matching affine
update; no resampling; int16 values unchanged). All runs (scout, TRIAGE, heavy TTA) and the evaluation use these files
(data/external/amos2totalseg/). The heavies read with nnU-Net NibabelIOWithReorient and are unaffected by the flip.
The rule is label-free ("reorient to the orientation of the scout's training data").

## 4. Systems (all frozen; nothing is fitted, tuned or recalibrated on TotalSeg)

- Scout: AMOS Mamba scout runs/amos/scout/best.pt (sha256 70dd1a33...), AMOS temperature (runs/amos/temperature/temperature.json,
  sha256 6d3286e8...), AMOS CT normalisation data/scout/amos/norm.json (sha256 28225ef1...), AMOS scout preprocessing
  (body crop at -500 HU + 10 voxel margin, resample to 160^3). Inference exactly as triage/external.py scout().
- Heavies: AMOS nnU-Net v2 3d_fullres fold 0 (checkpoint_final.pth sha256 53e63e80...) and AMOS U-Mamba-Bot 3d_fullres fold 0
  (sha256 b85a80e8...).
- Operating points: the locked AMOS v1.2 points in results/triage/locks/v12.json (sha256 646384e1..., created 2026-10-17):
  nnU-Net tau 0.5, kappa 10, beta 0, lambda index 6; U-Mamba tau 0.5, kappa 3, beta 0, lambda index 6; lambda grids from the AMOS
  fit_spec.json, floors from AMOS training metas, router risk, phi = 1, k_max 48, step 0.5, pool 2 (configs/triage.yaml sha256 3201bae1...,
  unchanged). TRIAGE runs with the project's heavy worker (triage/heavy/worker.py, mode "test"), as for FLARE22.
- Comparator ("heavy TTA"): the heavy's default inference, nnU-Net predictor at tile step 0.5 with 8-fold mirroring (tta1_s0.5).
- No wall-clock timing for this test (GPU 0 is shared); passes are reported.

## 5. Endpoint and hypothesis

- Per-volume endpoint: mean Dice over the mapped classes PRESENT in the reference (>= 1 reference voxel), in the common space.
  Classes absent from the reference are not in the primary endpoint; false positives on absent classes are therefore not penalised by it
  and are reported separately (number of absent mapped classes with predicted voxels, and their voxel count, per volume and arm).
- Secondary, descriptive: (a) mean Dice over present classes with reference volume >= 1 mL; (b) the project convention over all 12 classes
  (absent and not predicted = 1, absent but predicted = 0); per-class mean Dice and difference; scout-alone Dice (the worker's K = 0
  prediction) over present classes; heavy passes per volume (TRIAGE: windows + 7 x mirrored windows; heavy TTA: grid windows x 8).
- Paired difference per volume x_i = Dice(TRIAGE) - Dice(heavy TTA).
- H1-ext (per heavy): mean(x) > -0.005 (non-inferiority margin 0.5 Dice points). One-sided paired bootstrap, 5000 resamples of volumes,
  numpy default_rng(0) (triage.test.bootstrap), p = (1 + #{bootstrap means <= -0.005}) / 5001; 95 % percentile CI.
  Holm adjustment over the two heavies (nnU-Net, U-Mamba) of this test; H1-ext holds for a heavy if its Holm-adjusted p < 0.025.
- Poor heavy-TTA Dice is reported as domain shift (it affects both arms).

## 6. Reporting

results/external/amos2totalseg/: per_volume.csv, summary.json, README.md. Code: triage/external_cross.py (test "amos2totalseg").
All results are reported whether H1-ext passes or fails.
