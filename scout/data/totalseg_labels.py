import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from scout import config as C


def merge_case(args):
    root, cid, names = args
    out = root / "labels_organs" / f"{cid}.nii.gz"
    if out.exists():
        return cid, "present"
    ct = nib.load(str(root / cid / "ct.nii.gz"))
    lab = np.zeros(ct.shape[:3], dtype=np.uint8)
    for k, name in enumerate(names, start=1):
        f = root / cid / "segmentations" / f"{name}.nii.gz"
        if not f.exists():
            return cid, f"missing {name}"
        m = np.asanyarray(nib.load(str(f)).dataobj) > 0
        if m.shape != lab.shape:
            return cid, f"shape {name} {m.shape} vs {lab.shape}"
        lab[m] = k
    img = nib.Nifti1Image(lab, ct.affine, ct.header)
    img.set_data_dtype(np.uint8)
    tmp = out.with_suffix(".tmp.nii.gz")
    nib.save(img, str(tmp))
    tmp.rename(out)
    return cid, "ok"


def main(workers=24):
    cfg = C.load("totalseg")
    root = Path(cfg.data_root).expanduser()
    names = list(cfg.classes)[1:]
    (root / "labels_organs").mkdir(exist_ok=True)
    ids = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "ct.nii.gz").exists())
    bad = []
    with ProcessPoolExecutor(workers) as ex:
        for i, (cid, st) in enumerate(ex.map(merge_case, [(root, c, names) for c in ids], chunksize=4)):
            if st not in ("ok", "present"):
                bad.append((cid, st))
            if (i + 1) % 100 == 0:
                print(f"merged {i + 1}/{len(ids)}", flush=True)
    print(f"merged {len(ids)} cases, {len(bad)} problems: {bad[:10]}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 24))
