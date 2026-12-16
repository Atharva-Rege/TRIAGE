import json
import math
import pickle

import nibabel as nib
import numpy as np


def nnunet_axes(perm, affine, reader):
    out = []
    if reader == "NibabelIOWithReorient":
        ornt = nib.io_orientation(np.asarray(affine, dtype=np.float64))
        for j in range(3):
            a = int(perm[j])
            out.append((2 - int(ornt[a, 0]), bool(ornt[a, 1] < 0)))
    else:
        for j in range(3):
            out.append((2 - int(perm[j]), False))
    return out


def sliding_steps(size, patch, step):
    if size <= patch:
        return [0]
    n = int(math.ceil((size - patch) / (patch * step))) + 1
    actual = (size - patch) / (n - 1)
    return [int(np.round(actual * i)) for i in range(n)]


def monai_steps(size, patch, step):
    size = max(int(size), int(patch))
    interval = int(patch) if int(patch) == size else max(int(patch * step), 1)
    num = int(math.ceil(size / interval))
    n = next((d for d in range(num) if d * interval + patch >= size), 0) + 1
    return [i * interval - max(i * interval + patch - size, 0) for i in range(n)]


STEPS = {"nnunet": sliding_steps, "monai": monai_steps}


def heavy_shape(crop_shape, spacing, target):
    return [int(np.round(c * s / t)) for c, s, t in zip(crop_shape, spacing, target)]


class HeavyGeom:
    def __init__(self, native_shape, perm, affine, reader, bbox, crop_shape, spacing, target, patch, rule="nnunet"):
        self.steps = STEPS[rule]
        self.native_shape = [int(v) for v in native_shape]
        self.axes = nnunet_axes(perm, affine, reader)
        self.bbox_lo = [int(b[0]) for b in bbox]
        self.crop = [int(v) for v in crop_shape]
        self.heavy = heavy_shape(self.crop, spacing, target)
        self.patch = [int(v) for v in patch]
        self.ratio = [c / h for c, h in zip(self.crop, self.heavy)]

    def grid(self, step):
        st = [self.steps(self.heavy[k], self.patch[k], step) for k in range(3)]
        return [(a, b, c) for a in st[0] for b in st[1] for c in st[2]]

    def n_windows(self, step):
        n = 1
        for k in range(3):
            n *= len(self.steps(self.heavy[k], self.patch[k], step))
        return n

    def extent(self, k):
        return min(self.patch[k], self.heavy[k])

    def native_box(self, start):
        lo, hi, border = [], [], []
        for j in range(3):
            k, flip = self.axes[j]
            r = self.ratio[k]
            s = int(start[k])
            e0 = s * r - 0.5 + self.bbox_lo[k]
            e1 = (s + self.extent(k)) * r - 0.5 + self.bbox_lo[k]
            b0, b1 = s <= 0, s + self.patch[k] >= self.heavy[k]
            if flip:
                n = self.native_shape[j]
                e0, e1 = n - 1 - e1, n - 1 - e0
                b0, b1 = b1, b0
            lo.append(e0)
            hi.append(e1)
            border.append((b0, b1))
        return lo, hi, border

    def start_for_center(self, center):
        start = [0, 0, 0]
        for j in range(3):
            k, flip = self.axes[j]
            c = self.native_shape[j] - 1 - center[j] if flip else center[j]
            h = (c - self.bbox_lo[k] + 0.5) / self.ratio[k] - 0.5
            s = int(np.round(h - (self.patch[k] - 1) / 2.0))
            start[k] = int(min(max(s, 0), max(self.heavy[k] - self.patch[k], 0)))
        return tuple(start)

    def native_lengths(self):
        out = []
        for j in range(3):
            k, _ = self.axes[j]
            out.append(self.extent(k) * self.ratio[k])
        return out


def taper_1d(n_vox, e0, e1, taper, border):
    i0 = max(int(math.floor(e0 + 0.5)), 0)
    i1 = min(int(math.ceil(e1 - 0.5)), n_vox - 1)
    if i1 < i0:
        return i0, np.zeros(0, np.float32)
    x = np.arange(i0, i1 + 1, dtype=np.float64)
    u = (x - e0) / max(e1 - e0, 1e-6)
    w = np.ones_like(u)
    m = taper / 2.0
    if m > 0:
        if not border[0]:
            a = u < m
            w[a] = 0.5 * (1.0 - np.cos(np.pi * np.clip(u[a], 0, None) / m))
        if not border[1]:
            b = u > 1.0 - m
            w[b] = np.minimum(w[b], 0.5 * (1.0 - np.cos(np.pi * np.clip(1.0 - u[b], 0, None) / m)))
    return i0, w.astype(np.float32)


def native_profile(geom, start, taper):
    lo, hi, border = geom.native_box(start)
    sl, ws = [], []
    for j in range(3):
        i0, w = taper_1d(geom.native_shape[j], lo[j], hi[j], taper, border[j])
        sl.append(slice(i0, i0 + len(w)))
        ws.append(w)
    rho = ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]
    return tuple(sl), rho


def load_plans(pre_dir, configuration="3d_fullres"):
    plans = json.loads((pre_dir / "nnUNetPlans.json").read_text())
    c = plans["configurations"][configuration]
    return {"patch": [int(v) for v in c["patch_size"]], "spacing": [float(v) for v in c["spacing"]], "reader": plans.get("image_reader_writer", "SimpleITKIO"),
            "transpose": plans["transpose_forward"], "data_identifier": c["data_identifier"], "grid": plans.get("sliding_window_rule", "nnunet")}


def case_props(pre_dir, data_identifier, cid):
    with open(pre_dir / data_identifier / f"{cid}.pkl", "rb") as f:
        p = pickle.load(f)
    return {"bbox": [[int(a), int(b)] for a, b in p["bbox_used_for_cropping"]], "crop_shape": [int(v) for v in p["shape_after_cropping_and_before_resampling"]],
            "spacing": [float(v) for v in p["spacing"]]}


def geom_for_case(meta, plans, props):
    if plans["transpose"] != [0, 1, 2]:
        raise NotImplementedError("transpose_forward other than identity")
    return HeavyGeom(meta["native_shape"], meta["perm"], meta["affine"], plans["reader"], props["bbox"], props["crop_shape"], props["spacing"], plans["spacing"],
                     plans["patch"], plans.get("grid", "nnunet"))


class ScoutSpace:
    def __init__(self, meta, pool):
        g = meta["scout_grid"]
        self.origin = [float(v) for v in g["origin"]]
        self.step = [float(v) for v in g["step"]]
        self.shape = [int(v) for v in g["shape"]]
        self.pool = int(pool)

    def lengths(self, geom):
        return [n / (s * self.pool) for n, s in zip(geom.native_lengths(), self.step)]

    def native_center(self, start, length, pad):
        out = []
        for j in range(3):
            c_scout = (start[j] - pad[j] + length[j] / 2.0) * self.pool - 0.5
            out.append(self.origin[j] + self.step[j] * c_scout)
        return out

    def pooled_shape(self):
        return [int(math.ceil(s / self.pool)) for s in self.shape]

    def scout_start(self, native_lo, pad):
        return [int(np.round(((native_lo[j] - self.origin[j]) / self.step[j] + 0.5) / self.pool)) + pad[j] for j in range(3)]

    def native_to_index(self, axis, n):
        x = (np.arange(n, dtype=np.float64) - self.origin[axis]) / self.step[axis]
        idx = np.floor((x + 0.5) / self.pool).astype(np.int64)
        valid = (idx >= 0) & (idx < self.pooled_shape()[axis])
        return np.clip(idx, 0, self.pooled_shape()[axis] - 1), valid


def props_from_nnunet(props):
    return {"bbox": [[int(a), int(b)] for a, b in props["bbox_used_for_cropping"]],
            "crop_shape": [int(v) for v in props["shape_after_cropping_and_before_resampling"]], "spacing": [float(v) for v in props["spacing"]]}


def axis_map(geom, space):
    out = np.zeros((3, 3))
    for j in range(3):
        k, flip = geom.axes[j]
        r, lo = geom.ratio[k], geom.bbox_lo[k]
        a0, a1 = 0.5 * r - 0.5 + lo, r
        if flip:
            a0, a1 = geom.native_shape[j] - 1 - a0, -r
        out[k] = [j, a1 / space.step[j], (a0 - space.origin[j]) / space.step[j]]
    return out
