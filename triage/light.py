import time

import numpy as np
import torch
from scipy import ndimage

from scout import config as C
from scout.data.index import load_index
from scout.data.preprocess import normalize_t
from scout.data.splits import load_splits
from scout.grids import Grid, resample
from scout.io import append_jsonl, load_multichannel, read_json, read_jsonl, save_label_nifti
from scout.readout import labels_from_probs, paste_native, probs_from_logits, upsample_probs
from scout.timing import Timer, peak_mem_gb, reset_peak, write_done


def load_case_arrays(case, ds):
    t0 = time.perf_counter()
    vol = load_multichannel(case["images"], dtype=np.int16 if C.is_ct(ds) else np.float32)
    return vol, time.perf_counter() - t0


def body_bbox_gpu(ct, hu, margin):
    m = (ct[::2, ::2, ::2] > hu).cpu().numpy()
    lab, n = ndimage.label(m)
    shape = np.array(ct.shape)
    if n == 0:
        return np.zeros(3, int), shape
    sizes = np.bincount(lab.ravel())[1:]
    keep = lab == (int(np.argmax(sizes)) + 1)
    idx = [np.nonzero(keep.any(axis=tuple(b for b in range(3) if b != a)))[0] for a in range(3)]
    lo = np.array([i.min() for i in idx]) * 2
    hi = np.array([i.max() + 1 for i in idx]) * 2
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin, shape)
    return lo.astype(int), hi.astype(int)


def nonzero_bbox_gpu(data, margin):
    m = (data != 0).any(0)
    shape = np.array(m.shape)
    if not bool(m.any()):
        return np.zeros(3, int), shape
    lo, hi = [], []
    for a in range(3):
        ax = torch.nonzero(m.any(dim=tuple(b for b in range(3) if b != a))).reshape(-1)
        lo.append(int(ax.min()))
        hi.append(int(ax.max()) + 1)
    lo = np.maximum(np.array(lo) - margin, 0)
    hi = np.minimum(np.array(hi) + margin, shape)
    return lo.astype(int), hi.astype(int)


def load_light(ds, cfg, variant="mamba", device="cuda"):
    from scout.models.scout_net import build_scout

    vp = C.variant_paths(ds, variant)
    model = build_scout(cfg, variant)
    model.load_state_dict(torch.load(vp["scout"] / "best.pt", map_location="cpu", weights_only=False)["model"])
    model.to(device).eval()
    tp = vp["temperature"] / "temperature.json"
    temp = float(read_json(tp)["T"]) if tp.exists() else 1.0
    norm = read_json(cfg.paths["norm"]) if cfg.paths["norm"].exists() else {"kind": "per_case_zscore"}
    return model, temp, norm


def prepare(data_np, ds, cfg, norm, model, temperature, device="cuda", tm=None):
    tm = tm or Timer(sync=False)
    with tm("preprocess"):
        t = torch.from_numpy(np.ascontiguousarray(data_np)).to(device, non_blocking=True)
        if C.is_ct(ds):
            lo, hi = body_bbox_gpu(t[0], float(cfg.grids.body_hu), int(cfg.grids.crop_margin))
        else:
            lo, hi = nonzero_bbox_gpu(t, int(cfg.grids.crop_margin))
        sub = t[:, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].float()
        img_n = normalize_t(sub, ds, norm)
        n = int(cfg.grids.scout)
        img160 = resample(img_n, Grid.native(img_n.shape[1:]), Grid.scout(np.zeros(3), np.asarray(hi) - np.asarray(lo), n), "linear")
    with tm("scout"):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=img160.is_cuda):
            out = model(img160[None].float())
        P = probs_from_logits(out["logits"][0].float(), ds, temperature)
    return {"P": P, "lo": lo, "hi": hi, "n": n}


def readout(prep, native_shape, ds, tm=None):
    tm = tm or Timer(sync=False)
    with tm("readout"):
        Pn = upsample_probs(prep["P"], prep["lo"], prep["hi"], prep["n"])
        lab = labels_from_probs(Pn, ds)
        return paste_native(lab, native_shape, prep["lo"], prep["hi"])


def light_tag(variant):
    return "scout_only" if variant == "mamba" else f"scout_{variant}"


def run_light(ds, variant="mamba", split_name="test", force=False, log=print):
    cfg = C.load(ds)
    idx = load_index(ds, cfg)
    ids = load_splits(ds, cfg)[split_name]
    tag = light_tag(variant) + ("" if split_name == "test" else f"_{split_name}")
    d = cfg.paths["results"] / tag
    done = set() if force else {r["case"] for r in read_jsonl(d / "timings.jsonl")} if (d / "timings.jsonl").exists() else set()
    model, temp, norm = load_light(ds, cfg, variant)
    for i, cid in enumerate(ids):
        if cid in done and (d / "predictions" / f"{cid}.nii.gz").exists():
            continue
        vol, load_s = load_case_arrays(idx["cases"][cid], ds)
        tm = Timer(sync=True)
        reset_peak()
        prep = prepare(vol.data, ds, cfg, norm, model, temp, tm=tm)
        lab = readout(prep, vol.shape, ds, tm=tm)
        save_label_nifti(d / "predictions" / f"{cid}.nii.gz", lab.cpu().numpy(), vol.affine, vol.header, vol.perm)
        append_jsonl(d / "timings.jsonl", {"case": cid, "tag": tag, "seconds": tm.total(), "load_seconds": load_s, "timings": dict(tm.t), "peak_mem_gb": peak_mem_gb()})
        if (i + 1) % 20 == 0:
            log(f"light {ds}/{tag}: {i + 1}/{len(ids)}")
    rows = read_jsonl(d / "timings.jsonl")
    write_done(d, {"tag": tag, "variant": variant, "cases": ids}, {"median_seconds": float(np.median([r["seconds"] for r in rows])) if rows else 0.0})
    log(f"light {ds}/{tag}: done, {len(rows)} cases")
