import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from scout import config as C
from scout.data.index import load_index
from scout.data.preprocess import load_meta
from scout.data.splits import load_splits
from scout.io import load_nifti, read_json, write_json
from scout.readout import labels_from_probs, paste_native, probs_from_logits, upsample_probs
from triage import config as T
from triage.gain import class_floors, fix_counts, oracle_native, phi_from_counts, pool_native, router_field
from triage.geometry import case_props, geom_for_case, load_plans, native_profile
from triage.place import Layout, dedupe, greedy


def scout_temperature(ds, variant="mamba"):
    p = C.variant_paths(ds, variant)["temperature"] / "temperature.json"
    return float(read_json(p)["T"]) if p.exists() else 1.0


def scout_probs(ds, cid, temperature, variant="mamba"):
    z = np.load(C.variant_paths(ds, variant)["scout_pred"] / f"{cid}.npz")["logits"]
    return probs_from_logits(torch.from_numpy(z.astype(np.float32)), ds, temperature)


def light_native(P, meta, ds):
    lo, hi = meta["crop_lo"], meta["crop_hi"]
    if ds == "brats":
        lab = labels_from_probs(upsample_probs(P, lo, hi, P.shape[-1]).float(), ds)
    else:
        best = None
        lab = None
        for c in range(P.shape[0]):
            pc = upsample_probs(P[c:c + 1], lo, hi, P.shape[-1])[0].float()
            if best is None:
                best, lab = pc, torch.zeros(pc.shape, dtype=torch.uint8)
            else:
                m = pc > best
                best = torch.where(m, pc, best)
                lab[m] = c
    return paste_native(lab, meta["native_shape"], lo, hi).numpy()


class Confusion:
    def __init__(self, gt, pred, ds, n_classes):
        self.ds = ds
        self.k = n_classes
        self.c = self.counts(gt, pred)

    def counts(self, g, p):
        if self.ds == "brats":
            out = np.zeros((3, 3), np.int64)
            for i, (rg, rp) in enumerate(zip((g > 0, (g == 1) | (g == 3), g == 3), (p > 0, (p == 1) | (p == 3), p == 3))):
                tp = int((rg & rp).sum())
                out[i] = [tp, int(rp.sum()) - tp, int(rg.sum()) - tp]
            return out
        cm = np.bincount(g.astype(np.int64).ravel() * self.k + p.astype(np.int64).ravel(), minlength=self.k * self.k).reshape(self.k, self.k)
        tp = np.diag(cm)
        return np.stack([tp, cm.sum(0) - tp, cm.sum(1) - tp], 1)[1:].astype(np.int64)

    def update(self, g, old, new):
        self.c += self.counts(g, new) - self.counts(g, old)

    def dice(self):
        tp, fp, fn = self.c[:, 0].astype(np.float64), self.c[:, 1], self.c[:, 2]
        den = 2 * tp + fp + fn
        d = np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)
        return float(d.mean())


def paste_curve(gt, light, heavy, geom, starts, taper, beta, ds, n_classes):
    cur = light.copy()
    acc = np.zeros(gt.shape, np.float32)
    conf = Confusion(gt, cur, ds, n_classes)
    out = [conf.dice()]
    for st in starts:
        sl, rho = native_profile(geom, st, taper)
        if rho.size:
            acc[sl] += rho
            new = np.where(acc[sl] > beta, heavy[sl], light[sl])
            conf.update(gt[sl], cur[sl], new)
            cur[sl] = new
        out.append(conf.dice())
    return out


def roi_box(light, meta, margin_mm):
    fg = np.nonzero(light > 0)
    if not fg[0].size:
        return None
    sp = meta["spacing"]
    lo = [max(int(a.min()) - int(math.ceil(margin_mm / s)), 0) for a, s in zip(fg, sp)]
    hi = [min(int(a.max()) + 1 + int(math.ceil(margin_mm / s)), n) for a, s, n in zip(fg, sp, light.shape)]
    return lo, hi


def roi_rank(box, geom, grid):
    if box is None:
        return [], []
    lo, hi = box
    scored = []
    for st in grid:
        blo, bhi, _ = geom.native_box(st)
        ov = 1.0
        for j in range(3):
            ov *= max(0.0, min(bhi[j] + 0.5, hi[j]) - max(blo[j] + 0.5, lo[j]))
        scored.append((ov, st))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored], [o for o, _ in scored]


def roi_order(light, meta, geom, grid, margin_mm):
    return roi_rank(roi_box(light, meta, margin_mm), geom, grid)


def case_inputs(ds, cfg, idx, cid, heavy):
    meta = load_meta(cfg, cid)
    gt = load_nifti(idx["cases"][cid]["label"], dtype=np.uint8).data
    hv = load_nifti(T.heavy_val_dir(ds, heavy, cfg) / f"{cid}.nii.gz", dtype=np.uint8).data
    if tuple(gt.shape) != tuple(meta["native_shape"]) or hv.shape != gt.shape:
        raise ValueError(f"{cid}: shape mismatch gt {gt.shape} heavy {hv.shape} meta {meta['native_shape']}")
    return meta, gt, hv


def counts_job(args):
    ds, heavy, cid, threads = args
    torch.set_num_threads(threads)
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    meta, gt, hv = case_inputs(ds, cfg, idx, cid, heavy)
    P = scout_probs(ds, cid, scout_temperature(ds))
    light = light_native(P, meta, ds)
    n_classes = 4 if ds == "brats" else len(idx["classes"])
    return cid, fix_counts(gt, light, hv, ds, n_classes)


def case_job(args):
    ds, heavy, cid, phi, floors, seed = args
    cfg = T.load(ds)
    s = cfg.triage.sim
    torch.set_num_threads(int(s.threads))
    idx = load_index(ds, cfg)
    pre = T.heavy_preprocessed(ds, heavy, cfg)
    plans = load_plans(pre)
    meta, gt, hv = case_inputs(ds, cfg, idx, cid, heavy)
    n_classes = 4 if ds == "brats" else len(idx["classes"])
    P = scout_probs(ds, cid, scout_temperature(ds))
    light = light_native(P, meta, ds)
    geom = geom_for_case(meta, plans, case_props(pre, plans["data_identifier"], cid))
    step = float(cfg.triage.step)
    grid = geom.grid(step)
    N = len(grid)
    lay = Layout(meta, geom, int(s.pool), float(s.taper))
    space, prof, sizes, plo = lay.space, lay.prof, lay.sizes, lay.plo
    fields = {}
    for r in s.routers:
        if r in ("gain", "risk", "entropy", "fg"):
            fields[r] = lay.field(router_field(r, P, ds, phi, floors))
    fields["oracle"] = lay.padded(torch.from_numpy(pool_native(oracle_native(gt, light, hv, ds, n_classes), space)))
    s_shape = [fields["oracle"].shape[a] - sizes[a] + 1 for a in range(3)]
    mask = torch.zeros(s_shape, dtype=torch.bool)
    grid_at = {}
    for st in grid:
        lo, _, _ = geom.native_box(st)
        sp = tuple(min(max(v, 0), s_shape[a] - 1) for a, v in enumerate(space.scout_start(lo, plo)))
        mask[sp] = True
        grid_at.setdefault(sp, st)
    orders = {}
    for r in s.routers:
        if r in ("random", "roi"):
            continue
        orders[r] = lay.order(fields[r], N)
    for r in s.grid_routers:
        st, g = greedy(fields[r], prof, N, mask=mask)
        orders[f"{r}_grid"] = dedupe([grid_at[x] for x in st], g)
    if "random" in s.routers:
        perm = np.random.default_rng(seed).permutation(N)
        orders["random"] = ([grid[i] for i in perm], [1.0 - i / N for i in range(N)])
    if "roi" in s.routers:
        orders["roi"] = roi_order(light, meta, geom, grid, float(s.roi_margin_mm))
    curves = {}
    for name, (st, g) in orders.items():
        curves[name] = {"dice": paste_curve(gt, light, hv, geom, st, float(s.taper), float(s.paste_beta), ds, n_classes), "gains": [float(v) for v in g]}
    d_h = Confusion(gt, hv, ds, n_classes).dice()
    d_l = Confusion(gt, light, ds, n_classes).dice()
    full = paste_curve(gt, light, hv, geom, grid, float(s.taper), float(s.paste_beta), ds, n_classes)[-1]
    return {"case": cid, "N": N, "heavy_shape": geom.heavy, "D_H": d_h, "D_L": d_l, "D_full_grid": full, "curves": curves}


def lambda_curve(cases, name, points):
    gains = np.concatenate([np.asarray(c["curves"][name]["gains"], dtype=np.float64) for c in cases if c["curves"][name]["gains"]])
    lams = np.unique(np.quantile(gains, np.linspace(0, 1, points))) if gains.size else np.array([0.0])
    lams = np.concatenate([[np.inf], lams[::-1], [-np.inf]])
    ntot = float(sum(c["N"] for c in cases))
    out = []
    for lam in lams:
        ks, ds = 0, []
        for c in cases:
            g = np.asarray(c["curves"][name]["gains"], dtype=np.float64)
            below = np.nonzero(g < lam)[0]
            k = int(below[0]) if below.size else len(g)
            ks += k
            ds.append(c["curves"][name]["dice"][k])
        out.append((ks / ntot, float(np.mean(ds))))
    out.sort()
    return out


def fraction_curve(cases, name, n=101):
    out = []
    for f in np.linspace(0, 1, n):
        ds = []
        for c in cases:
            d = c["curves"][name]["dice"]
            ds.append(d[min(int(math.ceil(f * c["N"] - 1e-9)), len(d) - 1)])
        out.append((float(f), float(np.mean(ds))))
    return out


def first_reaching(curve, target):
    for f, d in curve:
        if d >= target:
            return f
    return None


def gap_area(curve, d_h):
    xs = np.array([0.0] + [f for f, _ in curve] + [1.0])
    ys = np.array([curve[0][1]] + [d for _, d in curve] + [curve[-1][1]])
    gap = np.maximum(0.0, d_h - ys)
    return float(np.sum(0.5 * (gap[1:] + gap[:-1]) * np.diff(xs)))


def summarize(ds, heavy, cases, cfg):
    s = cfg.triage.sim
    g = cfg.triage.gates
    d_h = float(np.mean([c["D_H"] for c in cases]))
    out = {"ds": ds, "heavy": heavy, "cases": len(cases), "D_H": d_h, "D_L": float(np.mean([c["D_L"] for c in cases])),
           "D_full_grid": float(np.mean([c["D_full_grid"] for c in cases])), "N_median": float(np.median([c["N"] for c in cases])),
           "N_range": [int(min(c["N"] for c in cases)), int(max(c["N"] for c in cases))], "routers": {}}
    curves = {}
    for name in cases[0]["curves"]:
        lc = lambda_curve(cases, name, int(s.lambda_points))
        fc = fraction_curve(cases, name)
        curves[name] = {"lambda": lc, "fraction": fc}
        out["routers"][name] = {"frac_at_tol_g0": first_reaching(lc, d_h - float(g.g0.tol)), "frac_at_tol_g1": first_reaching(lc, d_h - float(g.g1.tol)),
                                "area_lambda": gap_area(lc, d_h), "area_fraction": gap_area(fc, d_h),
                                "dice_at": {str(f): next(d for x, d in fc if abs(x - f) < 1e-9) for f in (0.1, 0.2, 0.3, 0.5)}}
    r = out["routers"]
    f0 = r["oracle"]["frac_at_tol_g0"]
    pm = g.g0.plan_max_frac.get(ds)
    out["G0"] = {"pass": f0 is not None and f0 <= float(g.g0.max_frac), "oracle_frac": f0, "max_frac": float(g.g0.max_frac),
                 "plan_max_frac": None if pm is None else float(pm), "pass_plan_threshold": None if pm is None else (f0 is not None and f0 <= float(pm))}
    if "gain" in r and "entropy" in r:
        fo, fg_ = r["oracle"]["frac_at_tol_g1"], r["gain"]["frac_at_tol_g1"]
        ae, ag = r["entropy"]["area_lambda"], r["gain"]["area_lambda"]
        out["G1"] = {"gain_frac": fg_, "oracle_frac": fo, "ratio": (fg_ / fo) if (fg_ is not None and fo) else None,
                     "area_gain": ag, "area_entropy": ae, "area_reduction": (1 - ag / ae) if ae > 0 else None}
        out["G1"]["pass"] = bool(out["G1"]["ratio"] is not None and out["G1"]["ratio"] <= float(g.g1.max_oracle_ratio)
                                 and out["G1"]["area_reduction"] is not None and out["G1"]["area_reduction"] >= float(g.g1.min_area_gain_vs_entropy))
    return out, curves


def run_sim(ds, heavy, log=print, cases=None, workers=None):
    cfg = T.load(ds)
    s = cfg.triage.sim
    out_dir = cfg.triage_paths["sim"] / heavy
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_splits(ds, cfg)
    ids = cases or split["val"]
    workers = workers or int(s.workers)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        counts = dict(ex.map(counts_job, [(ds, heavy, c, int(s.threads)) for c in ids]))
    total = sum(counts.values())
    phis = {c: phi_from_counts(total - counts[c]) if len(ids) > 1 else phi_from_counts(total) for c in ids}
    floors = class_floors([load_meta(cfg, c) for c in split["train"]], ds, float(s.floor_percentile))
    log(f"sim {ds}/{heavy}: counts done {time.time() - t0:.0f}s, phi (all val) {np.round(phi_from_counts(total), 3).tolist()}")
    jobs = [(ds, heavy, c, phis[c], floors, i) for i, c in enumerate(ids)]
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(case_job, jobs):
            res.append(r)
            log(f"sim {ds}/{heavy}: {r['case']} N={r['N']} D_L={r['D_L']:.4f} D_H={r['D_H']:.4f} full_grid={r['D_full_grid']:.4f} ({len(res)}/{len(ids)}, {time.time() - t0:.0f}s)")
    with open(out_dir / "cases.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    summ, curves = summarize(ds, heavy, res, cfg)
    summ["phi_all_val"] = phi_from_counts(total).tolist()
    summ["floors"] = floors.tolist()
    summ["settings"] = dict(s)
    summ["seconds"] = time.time() - t0
    write_json(out_dir / "summary.json", summ)
    write_json(out_dir / "curves.json", curves)
    return summ


def print_summary(summ, log=print):
    log(f"== {summ['ds']}/{summ['heavy']}: {summ['cases']} val cases, N(0.5) median {summ['N_median']:.0f} range {summ['N_range']}")
    log(f"   D_L {summ['D_L']:.4f}  D_H {summ['D_H']:.4f}  all-grid paste {summ['D_full_grid']:.4f}")
    for name, r in summ["routers"].items():
        f0 = r["frac_at_tol_g0"]
        log(f"   {name:12s} frac@D_H-0.002 {('%.3f' % f0) if f0 is not None else 'never':>6s}  area {r['area_lambda']:.5f}  dice@0.1/0.2/0.3/0.5 "
            + " ".join(f"{r['dice_at'][k]:.4f}" for k in ("0.1", "0.2", "0.3", "0.5")))
    log(f"   G0 {summ['G0']}")
    if "G1" in summ:
        log(f"   G1 {summ['G1']}")


if __name__ == "__main__":
    import sys

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    print_summary(run_sim(sys.argv[1], sys.argv[2]))
