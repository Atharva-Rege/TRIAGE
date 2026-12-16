import math
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from scout import config as C
from scout.data.index import class_names, load_index
from scout.data.splits import load_splits
from scout.io import write_json
from scout.timing import write_done


def surface(mask):
    if not mask.any():
        return mask
    er = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    return mask & ~er


def _crop(a, b, margin=2):
    m = a | b
    idx = np.nonzero(m)
    lo = [max(0, int(i.min()) - margin) for i in idx]
    hi = [min(s, int(i.max()) + 1 + margin) for i, s in zip(idx, m.shape)]
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    return a[sl], b[sl]


def surface_distances(a, b, spacing):
    sa, sb = surface(a), surface(b)
    dt_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    dt_a = ndimage.distance_transform_edt(~sa, sampling=spacing)
    return dt_b[sa], dt_a[sb]


def case_metrics(pred, gt, spacing, tol=2.0):
    pe, ge = bool(pred.any()), bool(gt.any())
    if not pe and not ge:
        return 1.0, 1.0, 0.0
    if pe != ge:
        return 0.0, 0.0, math.nan
    inter = np.logical_and(pred, gt).sum()
    dice = 2.0 * inter / (pred.sum() + gt.sum())
    a, b = _crop(pred, gt)
    dab, dba = surface_distances(a, b, spacing)
    nsd = (np.sum(dab <= tol) + np.sum(dba <= tol)) / max(len(dab) + len(dba), 1)
    hd95 = max(np.percentile(dab, 95), np.percentile(dba, 95))
    return float(dice), float(nsd), float(hd95)


def region_masks(lab, ds, n_classes):
    if ds == "brats":
        return {"WT": np.isin(lab, (1, 2, 3)), "TC": np.isin(lab, (1, 3)), "ET": lab == 3}
    return {c: lab == c for c in range(1, n_classes)}


def load_label(path):
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj).astype(np.int16), img.affine, np.asarray(img.header.get_zooms()[:3], dtype=float)


def eval_case(args):
    cid, pred_p, gt_p, ds, names, tol = args
    pred, pa, _ = load_label(pred_p)
    gt, ga, sp = load_label(gt_p)
    if pred.shape != gt.shape:
        raise ValueError(f"{cid}: prediction shape {pred.shape} != label shape {gt.shape}")
    if not np.allclose(pa, ga, atol=1e-3):
        raise ValueError(f"{cid}: prediction affine differs from label affine")
    rows = []
    pm = region_masks(pred, ds, len(names))
    gm = region_masks(gt, ds, len(names))
    for k in gm:
        d, n, h = case_metrics(pm[k], gm[k], sp, tol)
        rows.append({"case": cid, "class": k if ds == "brats" else names[k], "dice": d, "nsd": n, "hd95": h})
    return rows


def tag_dir(ds, tag):
    return C.paths(ds)["results"] / tag


def evaluate(ds, tags, workers=16, log=print, force=False):
    cfg = C.load(ds)
    ev = C.load_eval()
    split = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    names = class_names(ds, cfg, idx)
    tol = float(ev.nsd_tolerance_mm)
    done = []
    for tag in tags:
        d = tag_dir(ds, tag)
        if (d / "NOT_APPLICABLE.json").exists():
            log(f"skip {tag}: not applicable")
            continue
        out = d / "metrics.csv"
        pred_dir = d / "predictions"
        missing = [c for c in split["test"] if not (pred_dir / f"{c}.nii.gz").exists()]
        if missing:
            raise FileNotFoundError(f"{ds}/{tag}: {len(missing)} test predictions missing, e.g. {missing[:3]}")
        if out.exists() and not force and out.stat().st_mtime >= max((pred_dir / f"{c}.nii.gz").stat().st_mtime for c in split["test"]):
            done.append(tag)
            continue
        jobs = [(c, pred_dir / f"{c}.nii.gz", idx["cases"][c]["label"], ds, names, tol) for c in split["test"]]
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for rs in ex.map(eval_case, jobs) for r in rs]
        df = pd.DataFrame(rows)
        df.to_csv(out, index=False)
        if ds == "brats" and (tag in ev.main_tags or tag in ev.reference_tags or tag in ev.get("extra_lesionwise_tags", [])):
            from scout.eval.brats_lesionwise import lesionwise_table

            lw = lesionwise_table([(c, pred_dir / f"{c}.nii.gz", idx["cases"][c]["label"]) for c in split["test"]], workers)
            lw.to_csv(d / "lesionwise.csv", index=False)
        summ = df.groupby("class")[["dice", "nsd", "hd95"]].mean().to_dict()
        write_json(d / "metrics_summary.json", {"mean_dice": float(df.dice.mean()), "mean_nsd": float(df.nsd.mean()),
                                                 "mean_hd95": float(np.nanmean(df.hd95)), "hd95_nan": int(df.hd95.isna().sum()), "per_class": summ})
        write_done(d / "eval", {"tag": tag, "tol": tol, "cases": split["test"]})
        log(f"evaluated {ds}/{tag}: dice {df.dice.mean():.4f}")
        done.append(tag)
    return done
