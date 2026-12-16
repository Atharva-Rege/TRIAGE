import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np


class Volume:
    def __init__(self, data, affine, header, perm, spacing):
        self.data = data
        self.affine = affine
        self.header = header
        self.perm = perm
        self.spacing = spacing

    @property
    def shape(self):
        return self.data.shape[-3:]


def axis_perm(affine):
    rot = np.asarray(affine)[:3, :3]
    colnorm = np.linalg.norm(rot, axis=0)
    dirs = rot / np.maximum(colnorm, 1e-8)
    az = int(np.argmax(np.abs(dirs[2])))
    rest = [a for a in range(3) if a != az]
    return (az, rest[0], rest[1]), colnorm


def lr_axis(affine, perm):
    rot = np.asarray(affine)[:3, :3]
    dirs = rot / np.maximum(np.linalg.norm(rot, axis=0), 1e-8)
    a = int(np.argmax(np.abs(dirs[0])))
    return perm.index(a)


def load_nifti(path, dtype=np.float32):
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    perm, colnorm = axis_perm(img.affine)
    data = np.ascontiguousarray(np.transpose(arr, perm)).astype(dtype, copy=False)
    spacing = np.array([colnorm[p] for p in perm], dtype=np.float64)
    return Volume(data, img.affine, img.header, perm, spacing)


def load_multichannel(paths, dtype=np.float32):
    vols = [load_nifti(p, dtype) for p in paths]
    ref = vols[0]
    for v in vols[1:]:
        if v.shape != ref.shape or v.perm != ref.perm:
            raise ValueError(f"channel geometry mismatch in {paths}")
    data = np.stack([v.data for v in vols], 0)
    return Volume(data, ref.affine, ref.header, ref.perm, ref.spacing)


def to_native_order(arr, perm):
    inv = np.argsort(perm)
    return np.transpose(arr, inv)


def save_label_nifti(path, label_zyx, ref_affine, ref_header, perm, dtype=np.uint8):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(to_native_order(label_zyx.astype(dtype), perm))
    img = nib.Nifti1Image(arr, ref_affine)
    img.header.set_data_dtype(dtype)
    img.header.set_xyzt_units("mm", "sec")
    img.set_qform(ref_affine, code=1)
    img.set_sform(ref_affine, code=1)
    tmp = path.with_name(path.name + ".tmp.nii.gz")
    nib.save(img, str(tmp))
    os.replace(tmp, path)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_default)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=_default) + "\n")


def read_jsonl(path):
    out = []
    if not Path(path).exists():
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_npy(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
