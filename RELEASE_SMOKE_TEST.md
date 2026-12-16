# Release smoke test (maintainers, GPU server)

End-to-end check of the released weights with `triage.infer`, one test case per released (dataset, heavy model) pair, on the
server that holds the trained models and the data. The expected values are those of the paper's own test runs of the same
configuration (`paper_test` in `configs/release_points.yaml`, from `results/triage/<ds>/<run>/<heavy>/test_rows_windows.jsonl`).

## 0. Assemble and check the weights folder

The staging folder must contain, besides what `hf_staging/` already has, the scout's CT normalisation of every CT dataset
(`triage.infer` needs it; without it the scout input cannot be normalised as in training):

```bash
cd ~/MajorProject26-Mamba/SCOUT                       # the training checkout (adapt)
STAGE=/path/to/hf_staging
for ds in amos kits pancreas totalseg liver; do cp data/scout/$ds/norm.json $STAGE/scout/$ds/norm.json; done
sha256sum data/scout/amos/norm.json                   # must start with 28225ef1 (recorded in prereg/flare22/PLAN.md)
cd /path/to/TRIAGE                                    # the release checkout (this repository)
python tools/upload_weights.py $STAGE --dry-run       # rewrites SHA256SUMS including the norm files
python tools/check_release.py $STAGE --full-hash      # expect: "... checks passed, 0 warnings, 0 failed", exit 0
```

## 1. Environments

Run `triage.infer` with the scout environment (Mamba-2); the heavy stage runs in the heavy model's environment. With the
repository's `envs/` layout nothing needs to be set; otherwise:

```bash
export PYTHONPATH=$PWD
SCOUT_PY=envs/scout/bin/python
export TRIAGE_HEAVY_PYTHON=envs/nnunet/bin/python     # for nnunet_3d_fullres; envs/umamba/bin/python for umamba_bot
```

(`--heavy-python` per call overrides `TRIAGE_HEAVY_PYTHON`; by default `envs/<nnunet|umamba>/bin/python` is used when it exists.)

## 2. One case per pair

`$IMG` is the raw test image of the example case below, `$LAB` its reference label (the same files the paper used, e.g. from
`data/index/<ds>.json`: `cases[<case>].images` and `.label`). For BraTS, `$IMG` is the case folder
`.../BraTS-GLI-00003-000/` (files `-t1c`, `-t1n`, `-t2f`, `-t2w`).

```bash
W=$STAGE; OUT=smoke_out
run() {  # dataset heavy image label
  case $2 in nnunet_3d_fullres) HP=envs/nnunet/bin/python;; umamba_bot) HP=envs/umamba/bin/python;; esac
  $SCOUT_PY -m triage.infer --weights $W --dataset $1 --heavy $2 --input "$3" --output $OUT/$1_$2 --device cuda:0 --heavy-python $HP --save-windows \
    && $SCOUT_PY tools/compare_seg.py $OUT/$1_$2/$(basename "${3%/}" | sed -e 's/\.nii\.gz$//' -e 's/_0000$//').nii.gz "$4" --dataset $1
}
run amos nnunet_3d_fullres  $AMOS_IMG  $AMOS_LAB      # case amos_0008
run amos umamba_bot         $AMOS_IMG  $AMOS_LAB
run brats nnunet_3d_fullres $BRATS_DIR $BRATS_LAB     # case BraTS-GLI-00003-000 (folder)
run brats umamba_bot        $BRATS_DIR $BRATS_LAB
run kits nnunet_3d_fullres  $KITS_IMG  $KITS_LAB      # case case_00001
run kits umamba_bot         $KITS_IMG  $KITS_LAB
run pancreas nnunet_3d_fullres $PANC_IMG $PANC_LAB    # case pancreas_021
run pancreas umamba_bot        $PANC_IMG $PANC_LAB
run totalseg nnunet_3d_fullres $TSEG_IMG $TSEG_LAB    # case s0013
run totalseg umamba_bot        $TSEG_IMG $TSEG_LAB
run liver nnunet_3d_fullres $LIVER_IMG $LIVER_LAB     # case liver_10
run liver umamba_bot        $LIVER_IMG $LIVER_LAB
```

Equivalently, per pair, the pytest smoke test (it runs the same command and checks output geometry, label range and costs; with
`TRIAGE_SMOKE_REFERENCE` it also asserts the Dice of the example case within 0.02 and its window count within 10 %):

```bash
TRIAGE_WEIGHTS=$W TRIAGE_SMOKE_DATASET=amos TRIAGE_SMOKE_HEAVY=nnunet_3d_fullres TRIAGE_SMOKE_CASE=$AMOS_IMG TRIAGE_SMOKE_REFERENCE=$AMOS_LAB \
  $SCOUT_PY -m pytest -q -s tests/test_infer_gpu.py
```

## 3. What to expect

`<out>/<case>.json` holds `family`, `operating_point`, `windows`, `mirrored`, `passes`, `default_passes` (heavy TTA) and timings;
`compare_seg.py` prints the mean Dice exactly as the paper's runners score a volume. Per example case (paper's test run of the
same configuration, same image):

| Dataset | Heavy | Family (lock) | Example case | Windows | Mirrored | Passes | Heavy TTA passes | Mean Dice | Paper test: passes mean [min, max], mean Dice |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| BraTS | nnU-Net | free (`v12.json`) | BraTS-GLI-00003-000 | 2 | 0 | 2 | 64 | 0.9718 | 1.9 [1, 5], 0.9106 (200 cases) |
| BraTS | U-Mamba | free (`v12.json`) | BraTS-GLI-00003-000 | 2 | 0 | 2 | 64 | 0.9717 | 2.0 [1, 16], 0.9151 |
| AMOS | nnU-Net | free (`v12.json`) | amos_0008 | 7 | 7 | 56 | 3136 | 0.8691 | 61.2 [48, 80], 0.9018 (100) |
| AMOS | U-Mamba | free (`v12.json`) | amos_0008 | 7 | 4 | 35 | 3136 | 0.8688 | 42.8 [14, 73], 0.9047 |
| KiTS23 | nnU-Net | free (`v12.json`) | case_00001 | 48 | 12 | 132 | 2560 | 0.4715 | 68.2 [9, 179], 0.8008 (122) |
| KiTS23 | U-Mamba | heavy grid (`grid_kits_umamba_bot.json`) | case_00001 | 28 | 5 | 63 | 2560 | 0.4881 | 17.6 [2, 129], 0.8141 |
| Pancreas | nnU-Net | free (`v12.json`) | pancreas_021 | 41 | 5 | 76 | 512 | 0.6446 | 92.9 [62, 168], 0.6467 (70) |
| Pancreas | U-Mamba | heavy grid (`grid_pancreas_umamba_bot.json`) | pancreas_021 | 2 | 2 | 16 | 512 | 0.6156 | 34.3 [0, 120], 0.6586 |
| TotalSeg | nnU-Net | free (`v12_totalseg_nnunet_3d_fullres.json`) | s0013 | 7 | 6 | 49 | 192 | 0.9169 | 52.9 [8, 97], 0.9258 (89) |
| TotalSeg | U-Mamba | free (`v12_totalseg_umamba_bot.json`) | s0013 | 7 | 0 | 7 | 192 | 0.8881 | 15.4 [1, 57], 0.9368 |
| Liver | nnU-Net | heavy grid (`grid_liver_nnunet_3d_fullres.json`) | liver_10 | 5 | 0 | 5 | 2744 | 0.9271 | 28.6 [3, 167], 0.8386 (33) |
| Liver | U-Mamba | free (`v12_liver_umamba_bot.json`) | liver_10 | 1 | 0 | 1 | 2744 | 0.9252 | 4.5 [1, 21], 0.8451 |

Pass criteria:
- the command exits 0 and writes `<case>.nii.gz` with the input's shape and affine, labels within `0 .. n_classes-1`;
- `windows`, `mirrored`, `passes` equal the table (they are deterministic given the scout posterior; a difference of one window
  can come from GPU arithmetic in the scout's bf16 forward moving a gain across the price, nothing more);
- the mean Dice is within about 0.002 of the table (the paper's runner and `triage.infer` call the same selection, fusion and
  export functions; the free family computes only the passes it uses instead of all 48 windows with mirroring, which leaves the
  result identical, see `tests/test_infer.py::test_free_point_equals_fit_case_and_save_point`);
- `default_passes` equals the table's heavy TTA passes (same heavy preprocessing and grid).

Larger differences point at the scout input: a missing or wrong `norm.json` (CT), a different image file than the paper's
(e.g. a re-saved or reoriented copy), or the BraTS sequence order. If one pair fails, rerun it with `--keep-work` and compare
`<out>/.triage_work/<case>_P.npy` with the paper's light posterior `data/triage/<ds>/light/<case>.npy` (written by
`triage.pipeline.write_light`): they should agree to float16 rounding.

Optional, the full test split of one pair (compare the mean Dice and passes with `paper_test` and the paper's main table):

```bash
mkdir -p smoke_in && for c in $(python -c "import json;print(' '.join(json.load(open('splits/amos.json'))['test']))"); do
  ln -sf "$(python -c "import json;print(json.load(open('data/index/amos.json'))['cases']['$c']['images'][0])")" smoke_in/$c.nii.gz; done
$SCOUT_PY -m triage.infer --weights $W --dataset amos --heavy nnunet_3d_fullres --input smoke_in --output smoke_out/amos_full
```
