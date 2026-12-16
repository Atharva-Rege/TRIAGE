import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from scout.config import is_ct, to_cfg
from scout.grids import Grid, resample
from scout.io import lr_axis, load_multichannel, load_nifti, read_json, save_npy, write_json


def body_bbox_ct(img, hu, margin):
    m = img > hu
    lab, n = ndimage.label(m[::2, ::2, ::2])
    if n == 0:
        return np.zeros(3, int), np.array(img.shape)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = lab == (int(np.argmax(sizes)) + 1)
    idx = np.nonzero(keep)
    lo = np.array([i.min() for i in idx]) * 2
    hi = np.array([i.max() + 1 for i in idx]) * 2
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin, np.array(img.shape))
    return lo.astype(int), hi.astype(int)


def nonzero_bbox(data, margin=0):
    m = np.any(data != 0, axis=0)
    idx = np.nonzero(m)
    if len(idx[0]) == 0:
        return np.zeros(3, int), np.array(m.shape)
    lo = np.array([i.min() for i in idx])
    hi = np.array([i.max() + 1 for i in idx])
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin, np.array(m.shape))
    return lo.astype(int), hi.astype(int)


def label_channels(label, ds, n_classes):
    if ds == "brats":
        wt = (label == 1) | (label == 2) | (label == 3)
        tc = (label == 1) | (label == 3)
        et = label == 3
        return np.stack([wt, tc, et], 0)
    return label[None] == np.arange(n_classes).reshape(-1, 1, 1, 1)


def label_channels_t(label, ds, n_classes):
    if ds == "brats":
        wt = (label == 1) | (label == 2) | (label == 3)
        tc = (label == 1) | (label == 3)
        et = label == 3
        return torch.stack([wt, tc, et], 0)
    return label[None] == torch.arange(n_classes, device=label.device).view(-1, 1, 1, 1)


def load_case(case, ds):
    vol = load_multichannel(case["images"])
    lab = load_nifti(case["label"], dtype=np.uint8) if case.get("label") else None
    if lab is not None and lab.shape != vol.shape:
        raise ValueError(f"label shape {lab.shape} differs from image {vol.shape}")
    return vol, (lab.data if lab is not None else None)


def crop_box(data, ds, cfg):
    if is_ct(ds):
        return body_bbox_ct(data[0], float(cfg.grids.body_hu), int(cfg.grids.crop_margin))
    return nonzero_bbox(data, int(cfg.grids.crop_margin))


def normalize_t(x, ds, norm):
    if is_ct(ds):
        x = x.clamp(norm["p005"], norm["p995"])
        return (x - norm["mean"]) / max(norm["std"], 1e-6)
    out = torch.zeros_like(x)
    mask = (x != 0).any(0)
    for c in range(x.shape[0]):
        v = x[c][mask]
        if v.numel() > 1:
            out[c] = torch.where(mask, (x[c] - v.mean()) / v.std().clamp_min(1e-6), torch.zeros_like(x[c]))
    return out


def to_scout_grid(data_t, lo, hi, n, ds, norm):
    sub = data_t[:, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sub = normalize_t(sub.float(), ds, norm)
    local = Grid.native(sub.shape[1:])
    g = Grid.scout(np.zeros(3), np.asarray(hi) - np.asarray(lo), n)
    img = resample(sub, local, g, "linear")
    grid = Grid.scout(lo, hi, n)
    return img, grid


def soft_labels_t(label_t, lo, hi, n, ds, n_classes):
    sub = label_t[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    oh = label_channels_t(sub.long(), ds, n_classes).float()
    return F.adaptive_avg_pool3d(oh[None], (n, n, n))[0]


def compute_norm(ds, idx, split, cfg, workers=16, log=print):
    if not is_ct(ds):
        return {"kind": "per_case_zscore"}
    p = cfg.paths["norm"]
    if p.exists():
        return read_json(p)
    cases = [idx["cases"][c] for c in split["train"]]
    with ProcessPoolExecutor(workers) as ex:
        samples = list(ex.map(_fg_sample, cases))
    v = np.concatenate([s for s in samples if s.size])
    p005, p995 = np.percentile(v, [0.5, 99.5])
    vc = np.clip(v, p005, p995)
    norm = {"kind": "ct_foreground", "p005": float(p005), "p995": float(p995), "mean": float(vc.mean()), "std": float(vc.std()), "n": int(v.size)}
    write_json(p, norm)
    log(f"{ds} norm {norm}")
    return norm


def _fg_sample(case):
    vol, lab = load_case(case, "amos")
    fg = vol.data[0][lab > 0]
    rng = np.random.default_rng(0)
    if fg.size > 20000:
        fg = rng.choice(fg, 20000, replace=False)
    return fg.astype(np.float32)


def preprocess_case(args):
    cid, case, ds, cfg_d, norm, out_dir, n_classes = args
    torch.set_num_threads(2)
    out_dir = Path(out_dir)
    meta_p = out_dir / f"{cid}.json"
    if meta_p.exists() and (out_dir / f"{cid}_img.npy").exists() and (out_dir / f"{cid}_lab.npy").exists():
        return cid, read_json(meta_p)
    vol, lab = load_case(case, ds)
    cfgx = to_cfg(cfg_d)
    lo, hi = crop_box(vol.data, ds, cfgx)
    n = int(cfgx.grids.scout)
    data_t = torch.from_numpy(vol.data)
    img, grid = to_scout_grid(data_t, lo, hi, n, ds, norm)
    lab_t = torch.from_numpy(lab)
    soft = soft_labels_t(lab_t, lo, hi, n, ds, n_classes)
    save_npy(out_dir / f"{cid}_img.npy", img.numpy().astype(np.float16))
    save_npy(out_dir / f"{cid}_lab.npy", np.round(soft.numpy() * 255).astype(np.uint8))
    counts = label_channels(lab, ds, n_classes).reshape(n_classes if is_ct(ds) else 3, -1).sum(1)
    meta = {
        "case": cid,
        "native_shape": list(vol.shape),
        "spacing": vol.spacing.tolist(),
        "perm": list(vol.perm),
        "affine": np.asarray(vol.affine).tolist(),
        "lr_axis": lr_axis(vol.affine, vol.perm),
        "crop_lo": lo.tolist(),
        "crop_hi": hi.tolist(),
        "scout_grid": grid.to_dict(),
        "class_voxels": counts.tolist(),
    }
    write_json(meta_p, meta)
    return cid, meta


def preprocess_all(ds, idx, split, cfg, norm, workers=None, log=print):
    out_dir = cfg.paths["pre"]
    out_dir.mkdir(parents=True, exist_ok=True)
    n_classes = len(idx["classes"]) if is_ct(ds) else 3
    ids = split["train"] + split["val"] + split["test"]
    workers = workers or min(24, os.cpu_count() or 4)
    cfg_d = {"grids": dict(cfg.grids)}
    jobs = [(c, idx["cases"][c], ds, cfg_d, norm, str(out_dir), n_classes) for c in ids]
    metas = {}
    with ProcessPoolExecutor(workers) as ex:
        for i, (cid, meta) in enumerate(ex.map(preprocess_case, jobs)):
            metas[cid] = meta
            if (i + 1) % 50 == 0:
                log(f"preprocessed {i + 1}/{len(jobs)}")
    return metas


def load_meta(cfg, cid):
    return read_json(cfg.paths["pre"] / f"{cid}.json")


def load_pre(cfg, cid, mmap=True):
    d = cfg.paths["pre"]
    mode = "r" if mmap else None
    img = np.load(d / f"{cid}_img.npy", mmap_mode=mode)
    lab = np.load(d / f"{cid}_lab.npy", mmap_mode=mode)
    return img, lab
