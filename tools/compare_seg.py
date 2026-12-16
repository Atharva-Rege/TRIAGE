"""Mean Dice of a segmentation against a reference, as the paper's runners score a volume (triage.fuse.seg_dice): the mean over the
foreground classes 1..n_classes-1 (BraTS: over the regions WT = {1,2,3}, TC = {1,3}, ET = {3}), a class absent from both counting 1.
  python tools/compare_seg.py <prediction.nii.gz> <reference.nii.gz> --dataset amos
Needs numpy and nibabel only. Prints per-class Dice and the mean; exit 1 if the two volumes differ in shape.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def region_masks(lab):
    return [lab > 0, (lab == 1) | (lab == 3), lab == 3]  # triage.fuse.region_masks


def seg_dice(seg, gt, regions, n_classes):
    pairs = list(zip(region_masks(seg), region_masks(gt))) if regions else [(seg == c, gt == c) for c in range(1, n_classes)]
    out = []
    for a, b in pairs:
        s = int(a.sum()) + int(b.sum())
        out.append(1.0 if s == 0 else 2.0 * int((a & b).sum()) / s)
    return out


def main(argv=None):
    import nibabel as nib
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prediction")
    ap.add_argument("reference")
    ap.add_argument("--dataset", required=True, choices=("amos", "brats", "kits", "pancreas", "totalseg", "liver"))
    a = ap.parse_args(argv)
    n = int(yaml.safe_load(open(ROOT / "configs" / "release_points.yaml"))["datasets"][a.dataset]["n_classes"])
    p, r = nib.load(a.prediction), nib.load(a.reference)
    pa, ra = np.asarray(p.dataobj).astype(np.int16), np.asarray(r.dataobj).astype(np.int16)
    if pa.shape != ra.shape:
        print(f"shape {pa.shape} vs reference {ra.shape}")
        return 1
    if not np.allclose(p.affine, r.affine, atol=1e-3):
        print("warning: affines differ by more than 1e-3", file=sys.stderr)
    d = seg_dice(pa, ra, a.dataset == "brats", n)
    names = ["WT", "TC", "ET"] if a.dataset == "brats" else [str(c) for c in range(1, n)]
    print(json.dumps({"mean_dice": float(np.mean(d)), "dice": dict(zip(names, d))}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
