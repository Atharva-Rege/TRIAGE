import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scout import config as C
from scout.data.index import load_index
from scout.data.preprocess import load_meta
from scout.io import load_nifti, read_json, read_jsonl, write_json
from triage import config as T
from triage.fit2 import miss_dir, train_floors, v2cfg, v2_dir
from triage.geometry import case_props, geom_for_case, load_plans, native_profile
from triage.miss import miss_risk, scout_spacing, zdist_mm
from triage.oof import oof_paths
from triage.place import Layout
from triage.sim import light_native, scout_probs, scout_temperature


def regions(lab):
    return [lab > 0, (lab == 1) | (lab == 3), lab == 3]


class Score:
    def __init__(self, ds, gt, k):
        self.ds, self.k = ds, k
        self.g = [r.astype(np.int64) for r in regions(gt)] if ds == "brats" else gt.astype(np.int64)

    def cm(self, pred, mask=None):
        if self.ds == "brats":
            out = []
            for g, p in zip(self.g, regions(pred)):
                gg, pp = (g, p) if mask is None else (g[mask], p[mask])
                out.append(np.bincount(gg.ravel() * 2 + pp.ravel().astype(np.int64), minlength=4).reshape(2, 2))
            return np.stack(out)
        gg, pp = (self.g, pred) if mask is None else (self.g[mask], pred[mask])
        return np.bincount(gg.ravel() * self.k + pp.ravel().astype(np.int64), minlength=self.k * self.k).reshape(self.k, self.k)

    def dice(self, cm):
        if self.ds == "brats":
            tp, fp, fn = cm[:, 1, 1], cm[:, 0, 1], cm[:, 1, 0]
        else:
            tp = np.diag(cm)[1:]
            fp = cm.sum(0)[1:] - tp
            fn = cm.sum(1)[1:] - tp
        den = 2 * tp + fp + fn
        return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)

    def mean(self, cm):
        return float(self.dice(cm).mean())

    def swap(self, cm, old, new, mask):
        return cm - self.cm(old, mask) + self.cm(new, mask)


def coverage(geom, starts, taper, shape):
    acc = np.zeros(shape, np.float32)
    for st in starts:
        sl, rho = native_profile(geom, tuple(st), taper)
        if rho.size:
            acc[sl] += rho
    return acc


def case_geom(ds, cid, meta):
    pre = T.nnunet_preprocessed(ds)
    plans = load_plans(pre)
    return geom_for_case(meta, plans, case_props(pre, plans["data_identifier"], cid))


def pair_components(L, H, k):
    import cc3d

    pair = np.where(L != H, L.astype(np.uint32) * k + H.astype(np.uint32) + 1, 0).astype(np.uint32)
    return cc3d.connected_components(pair, connectivity=26)


def val_case(args):
    ds, heavy, cid, saved, threads, heavy_dir, light_path = args
    torch.set_num_threads(threads)
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    meta = load_meta(cfg, cid)
    k = 4 if ds == "brats" else len(idx["classes"])
    gt = load_nifti(idx["cases"][cid]["label"], dtype=np.uint8).data
    H = load_nifti((heavy_dir or T.heavy_val_dir(ds, heavy, cfg)) / f"{cid}.nii.gz", dtype=np.uint8).data
    P = torch.from_numpy(np.load(light_path).astype(np.float32)) if light_path else scout_probs(ds, cid, scout_temperature(ds))
    L = light_native(P, meta, ds)
    S = Score(ds, gt, k)
    geom = case_geom(ds, cid, meta)
    out = {"case": cid, "L": S.dice(S.cm(L)).tolist(), "H": S.dice(S.cm(H)).tolist(), "points": {}}
    for name, sv in saved.items():
        Tp = load_nifti(sv["file"], dtype=np.uint8).data
        acc = coverage(geom, sv["starts"], sv["taper"], gt.shape)
        cov, core = acc > 0, acc >= 0.5
        cmT = S.cm(Tp)
        cmX = S.swap(cmT, Tp, H, (Tp != H) & ~cov)
        cmR = S.swap(cmX, Tp, H, (Tp != H) & cov & ~core)
        rec = {"T": S.dice(cmT).tolist(), "X": S.dice(cmX).tolist(), "R": S.dice(cmR).tolist(), "k": len(sv["starts"]), "cov_frac": float(cov.mean()),
               "passes": sv["passes"]}
        if ds == "brats":
            miss = np.zeros(gt.shape, bool)
            for r, (tr, hr) in enumerate(zip(regions(Tp), regions(H))):
                g = S.g[r].astype(bool)
                miss |= (tr != g) & (hr == g)
            miss &= ~cov
        else:
            miss = (Tp != gt) & (H == gt) & ~cov
        if miss.any():
            cc = pair_components(L, H, k)
            touch_ids = np.unique(cc[cov & (cc > 0)])
            touch = np.isin(cc, touch_ids[touch_ids > 0]) & miss
            base = S.mean(cmT)
            rec["out_gain_all"] = S.mean(S.swap(cmT, Tp, H, miss)) - base
            rec["out_gain_touch"] = S.mean(S.swap(cmT, Tp, H, touch)) - base
        else:
            rec["out_gain_all"] = rec["out_gain_touch"] = 0.0
        if ds != "brats":
            ab = []
            for c in range(1, k):
                if not (gt == c).any() and (Tp == c).any():
                    t = Tp == c
                    ab.append({"cls": c, "T_vox": int(t.sum()), "rim_share": float((t & ~core).mean() / max(t.mean(), 1e-12)), "H_vox": int((H == c).sum()),
                               "L_vox": int((L == c).sum())})
            rec["absent_fp"] = ab
        out["points"][name] = rec
    return out


def run_val_audit(ds, heavy, tag, points, log=print, heavy_dir=None, out_name=None):
    v = v2cfg()
    rows = read_jsonl(v2_dir(ds, heavy) / f"{tag}_rows_windows.jsonl")
    per = {}
    for w in rows:
        for sv in w.get("saved", []):
            name = sv["variant"]
            if name in points:
                f = sorted(Path(sv["dir"]).glob(f"{w['case']}.*"))
                per.setdefault(w["case"], {})[name] = {"file": str(f[0]), "starts": sv["starts"], "taper": sv["taper"], "passes": sv["passes"]}
    jobs = [(ds, heavy, c, s, 4, heavy_dir, None) for c, s in sorted(per.items())]
    with ProcessPoolExecutor(int(v.miss.workers)) as ex:
        res = list(ex.map(val_case, jobs))
    summ = {"ds": ds, "heavy": heavy, "tag": tag, "cases": len(res), "points": {}}
    for name in points:
        R = [r for r in res if name in r["points"]]
        if not R:
            continue
        Tm, X, Rr = (np.array([np.mean(r["points"][name][key]) for r in R]) for key in ("T", "X", "R"))
        Hm = np.array([np.mean(r["H"]) for r in R])
        ga = np.array([r["points"][name]["out_gain_all"] for r in R])
        gt_ = np.array([r["points"][name]["out_gain_touch"] for r in R])
        d = Tm - Hm
        summ["points"][name] = {"delta": float(d.mean()), "outside": float((X - Tm).mean()), "rim": float((Rr - X).mean()), "core": float((Hm - Rr).mean()),
                                "outside_median": float(np.median(X - Tm)), "outside_max": float((X - Tm).max()),
                                "tail_1pt": int((d < -float(v.gates.tail_points)).sum()), "tail_loss": float(np.mean(np.maximum(0.0, -d - float(v.gates.tail_points)))),
                                "out_gain_all": float(ga.mean()), "out_gain_touch": float(gt_.mean()),
                                "touch_share": float(gt_.sum() / ga.sum()) if ga.sum() > 0 else None,
                                "absent_fp": sum(len(r["points"][name].get("absent_fp", [])) for r in R),
                                "passes": float(np.mean([r["points"][name]["passes"] for r in R]))}
        s = summ["points"][name]
        log(f"E1 {ds}/{heavy}/{name}: delta {s['delta']*100:+.3f} pts = -(outside {s['outside']*100:.3f} + rim {s['rim']*100:.3f} + core {s['core']*100:.3f}); "
            f"outside median {s['outside_median']*100:.3f} max {s['outside_max']*100:.3f}; scans >1pt below heavy {s['tail_1pt']}; tail loss {s['tail_loss']*100:.3f}; "
            f"touching share of outside gain {s['touch_share']}; absent-organ FP {s['absent_fp']}; passes {s['passes']:.1f}")
    summ["cases_detail"] = res
    write_json(v2_dir(ds, heavy) / (out_name or f"{tag}_audit.json"), summ)
    return summ


def bu_case(args):
    ds, cid, taper, lam, table, floors, oof, threads = args
    torch.set_num_threads(threads)
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    meta = load_meta(cfg, cid)
    k = 4 if ds == "brats" else len(idx["classes"])
    P = torch.from_numpy(np.load(oof_paths(ds)["probs"] / f"{cid}_P.npy").astype(np.float32)) if oof else scout_probs(ds, cid, scout_temperature(ds))
    gt = load_nifti(idx["cases"][cid]["label"], dtype=np.uint8).data
    L = light_native(P, meta, ds)
    geom = case_geom(ds, cid, meta)
    S = Score(ds, gt, k)
    base = S.cm(L)
    tab = torch.load(table, weights_only=True)
    sp, zd = scout_spacing(meta), zdist_mm(meta)
    fields = {"r": miss_risk(P, None, sp, zd, floors, ds == "brats", False), "miss": miss_risk(P, tab, sp, zd, floors, ds == "brats", True),
              "miss_nopres": miss_risk(P, tab, sp, zd, floors, ds == "brats", False), "pres": miss_risk(P, None, sp, zd, floors, ds == "brats", True)}
    n_grid = geom.n_windows(0.5)
    lay = Layout(meta, geom, 2, taper)
    orders = {kk: lay.order(lay.field(f), min(n_grid, 96)) for kk, f in fields.items()}
    K = sum(1 for g in orders["r"][1] if g >= lam)
    out = {"case": cid, "K": K, "L": S.mean(base)}
    for kk, (st, _) in orders.items():
        acc = coverage(geom, st[:K], taper, gt.shape)
        U = acc <= 0
        out[kk] = S.mean(S.swap(base, L, gt, U & (L != gt))) - out["L"]
        Kx = sum(1 for g in orders[kk][1] if g >= lam)
        out[f"{kk}_K_at_lam"] = Kx
    return out


def run_g5(ds, heavy="nnunet_3d_fullres", split="oof", log=print):
    v = v2cfg()
    lock = json.loads((C.work_root() / "results" / "triage" / "lock.json").read_text())["pairs"][ds][heavy]["selected"]
    floors = train_floors(ds)
    if split == "oof":
        cf = read_json(miss_dir(ds) / "crossfit.json")["folds"]
        jobs = [(ds, c, float(lock["taper"]), float(lock["lam"]), str(miss_dir(ds) / f"table_cf{f}.pt"), floors, True, 4) for f, fl in enumerate(cf) for c in fl]
    else:
        from scout.data.splits import load_splits

        ids = load_splits(ds, T.load(ds))["val"]
        jobs = [(ds, c, float(lock["taper"]), float(lock["lam"]), str(miss_dir(ds) / "table.pt"), floors, False, 4) for c in ids]
    with ProcessPoolExecutor(int(v.miss.workers)) as ex:
        res = list(ex.map(bu_case, jobs))
    summ = {"ds": ds, "split": split, "cases": len(res), "taper": lock["taper"], "lam": lock["lam"], "K_mean": float(np.mean([r["K"] for r in res]))}
    for kk in ("r", "miss", "miss_nopres", "pres"):
        b = np.array([r[kk] for r in res])
        summ[kk] = {"B_U_mean": float(b.mean()), "B_U_median": float(np.median(b)), "share_over_0.5pt": float((b > 0.005).mean()),
                    "K_at_lam": float(np.mean([r[f"{kk}_K_at_lam"] for r in res]))}
    base = summ["r"]["B_U_mean"]
    for kk in ("miss", "miss_nopres", "pres"):
        summ[kk]["reduction_vs_r"] = 1.0 - summ[kk]["B_U_mean"] / base if base > 0 else None
    summ["G5_reduction_pass"] = bool(summ["miss"]["reduction_vs_r"] is not None and summ["miss"]["reduction_vs_r"] >= float(v.gates.g5.min_reduction))
    summ["cases_detail"] = res
    write_json(miss_dir(ds) / f"g5_{split}.json", summ)
    log(f"G5 {ds} ({split}, {len(res)} scans, K {summ['K_mean']:.1f} matched windows): uncovered scout error B_U mean "
        + ", ".join(f"{kk} {summ[kk]['B_U_mean']*100:.3f} pts" for kk in ("r", "miss", "miss_nopres", "pres"))
        + f"; reduction miss vs r {summ['miss']['reduction_vs_r']}; G5 part 1 {'PASS' if summ['G5_reduction_pass'] else 'FAIL'}")
    return summ


def e4_case(args):
    ds, cid = args
    torch.set_num_threads(4)
    cfg = T.load(ds)
    P = scout_probs(ds, cid, scout_temperature(ds))
    from scout.data.preprocess import load_pre

    lab = np.asarray(load_pre(cfg, cid)[1])
    if ds == "brats":
        truth = torch.from_numpy(lab > 127)
        pred = P > 0.5
        conf = torch.maximum(P, 1 - P)
        hi = conf >= 0.99
        wrong = pred != truth
        return [[int((hi[r]).sum()), int((hi[r] & wrong[r]).sum()), int(wrong[r].sum())] for r in range(3)]
    truth = torch.from_numpy(lab.argmax(0))
    conf, pred = P.max(0)
    hi = conf >= 0.99
    wrong = pred != truth
    out = []
    for c in range(P.shape[0]):
        m = pred == c
        out.append([int((hi & m).sum()), int((hi & m & wrong).sum()), int((m & wrong).sum())])
    return out


def run_e4(ds, log=print):
    from scout.data.splits import load_splits

    ids = load_splits(ds, T.load(ds))["val"]
    with ProcessPoolExecutor(16) as ex:
        res = np.array(list(ex.map(e4_case, [(ds, c) for c in ids])))
    tot = res.sum(0)
    out = {"ds": ds, "cases": len(ids), "per_class": [{"confident": int(a), "confident_wrong": int(b), "wrong": int(w),
                                                       "wrong_rate_confident": float(b / max(a, 1)), "share_of_errors_confident": float(b / max(w, 1))}
                                                      for a, b, w in tot]}
    write_json(miss_dir(ds) / "e4_val.json", out)
    log(f"E4 {ds} val: share of the scout's wrong voxels made at >= 0.99 confidence per class: "
        + " ".join(f"{e['share_of_errors_confident']:.2f}" for e in out["per_class"]))
    return out
