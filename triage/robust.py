import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy import ndimage, stats

from scout import config as C
from scout.io import load_nifti, read_jsonl, write_json
from triage import config as T
from triage.gain import gain_field
from triage.geometry import HeavyGeom, case_props, load_plans, native_profile
from triage.heavy.monai_heavy import RECIPE
from triage.knobs import knob_tag
from triage.lock import lock_entry

HEAVIES = ("nnunet_3d_fullres", "umamba_bot")
BINS = [0.0, 0.5, 0.9, 0.99, 1.01]


def out_dir(ds):
    return T.paths(ds)["root"] / "robust"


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

    def swap(self, cm, old, new, mask):
        return cm - self.cm(old, mask) + self.cm(new, mask)


def native_index(grid, shape):
    out, valid = [], []
    for a in range(3):
        x = (np.arange(shape[a], dtype=np.float64) - grid["origin"][a]) / grid["step"][a]
        i = np.floor(x + 0.5).astype(np.int64)
        valid.append((i >= 0) & (i < grid["shape"][a]))
        out.append(np.clip(i, 0, grid["shape"][a] - 1))
    v = valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :]
    return np.ix_(*out), v


def coverage(geom, starts, taper, shape):
    acc = np.zeros(shape, np.float32)
    for st in starts:
        sl, rho = native_profile(geom, tuple(st), taper)
        if rho.size:
            acc[sl] += rho
    return acc


def spec_for(ds, heavy):
    # a heavy that declined on validation has no test spec; cases and floors are shared, so take another heavy's
    for h in (heavy, *HEAVIES):
        p = T.paths(ds)["root"] / "test" / h / "test_spec.json"
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"no test spec for {ds}")


def monai(ds, heavy):
    return (C.ROOT / spec_for(ds, heavy)["model_dir"] / RECIPE).exists()


def plans_for(ds, heavy=HEAVIES[0]):
    if monai(ds, heavy):
        p = load_plans(T.heavy_preprocessed(ds, heavy))
        return {k: p[k] for k in ("patch", "spacing", "reader", "grid", "data_identifier")}
    spec = spec_for(ds, heavy)
    raw = json.loads((C.ROOT / spec["model_dir"] / "plans.json").read_text())
    c3 = raw["configurations"]["3d_fullres"]
    return {"patch": c3["patch_size"], "spacing": c3["spacing"], "reader": raw["image_reader_writer"]}


def props(ds, workers=16, log=print):
    p = out_dir(ds) / "props_test.json"
    if p.exists():
        return json.loads(p.read_text())
    cfg = T.load(ds)
    spec = spec_for(ds, HEAVIES[0])
    p.parent.mkdir(parents=True, exist_ok=True)
    job = {"reader": plans_for(ds)["reader"], "cases": {c["case"]: c["images"] for c in spec["cases"]}, "out": str(p), "workers": workers}
    jp = out_dir(ds) / "props_job.json"
    jp.write_text(json.dumps(job))
    env = cfg.triage.heavies[HEAVIES[0]].env
    rc = subprocess.run([str(C.ROOT / "envs" / env / "bin" / "python"), "-m", "triage.robust_props", str(jp)], cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"props {ds} failed")
    log(f"robust {ds}: props for {len(job['cases'])} test cases")
    return json.loads(p.read_text())


def props_for(ds, heavy, workers=16, log=print):
    if not monai(ds, heavy):
        return props(ds, workers, log)
    pre, di = T.heavy_preprocessed(ds, heavy), plans_for(ds, heavy)["data_identifier"]
    return {c["case"]: case_props(pre, di, c["case"]) for c in spec_for(ds, heavy)["cases"]}


def case_job(args):
    ds, cid, sc, geo, floors, wins, locks = args
    torch.set_num_threads(2)
    meta = sc["meta"]
    shape = tuple(meta["native_shape"])
    gt = load_nifti(sc["gt"], dtype=np.uint8).data
    L = load_nifti(str(C.paths(ds)["results"] / "scout_only" / "predictions" / f"{cid}.nii.gz"), dtype=np.uint8).data
    P = torch.from_numpy(np.load(sc["light"]).astype(np.float32))
    k = 4 if ds == "brats" else P.shape[0]
    risk = gain_field(P, ds, np.ones(P.shape[0]), np.asarray(floors)).numpy()
    Pn = P.numpy()
    ix, valid = native_index(meta["scout_grid"], shape)
    vol = float(np.prod(meta["scout_grid"]["step"]))
    r_nat = np.where(valid, risk[ix] / vol, 0.0).astype(np.float32)
    conf = None if ds == "brats" else np.where(valid, Pn.max(0)[ix], 1.0).astype(np.float32)
    S = Score(ds, gt, k)
    fg = regions(gt)[0] if ds == "brats" else gt > 0
    cmL = S.cm(L)
    out = {"case": cid, "fg_vox": int(fg.sum()), "L_dice": S.dice(cmL).tolist(), "heavies": {}}
    for hk in wins:
        w, lk = wins[hk], locks[hk]
        pr, plans = geo[hk]
        geom = HeavyGeom(meta["native_shape"], meta["perm"], meta["affine"], plans["reader"], pr["bbox"], pr["crop_shape"], pr["spacing"], plans["spacing"],
                         plans["patch"], plans.get("grid", "nnunet"))
        K = w.get("saved_k", sum(1 for g in w["gains"] if g >= lk["lam"]))
        if geom.n_windows(0.5) != w["n_grid"]:
            raise RuntimeError(f"{cid} {hk}: n_grid {geom.n_windows(0.5)} vs {w['n_grid']}")
        acc = coverage(geom, w["starts"][:K], lk["taper"], shape)
        cov, core = acc > 0, acc >= 0.5
        H = load_nifti(str(C.paths(ds)["results"] / knob_tag(hk, "tta1_s0.5") / "predictions" / f"{cid}.nii.gz"), dtype=np.uint8).data
        Tp = load_nifti(str(C.paths(ds)["results"] / lk.get("tag", f"triage_{hk}_risk_lamstar") / "predictions" / f"{cid}.nii.gz"), dtype=np.uint8).data
        cmT, cmH = S.cm(Tp), S.cm(H)
        out_m = ~cov
        cmX = S.swap(cmT, Tp, H, (Tp != H) & out_m)
        cmR = S.swap(cmX, Tp, H, (Tp != H) & cov & ~core)
        cmB = S.swap(cmT, Tp, gt, (Tp != gt) & out_m)
        rec = {"version": lk.get("version"), "K": K, "cov_frac": float(cov.mean()), "cov_fg_frac": float((cov & fg).sum() / max(int(fg.sum()), 1)),
               "T_eq_L_outside": float((Tp[out_m] == L[out_m]).mean()) if out_m.any() else 1.0,
               "T_dice": S.dice(cmT).tolist(), "H_dice": S.dice(cmH).tolist(), "X_dice": S.dice(cmX).tolist(), "R_dice": S.dice(cmR).tolist(),
               "B_dice": S.dice(cmB).tolist(), "risk_total": float(r_nat.sum()), "risk_outside": float(r_nat[out_m].sum())}
        if ds != "brats":
            bins = []
            for b in range(len(BINS) - 1):
                m = (Tp != H) & out_m & (conf >= BINS[b]) & (conf < BINS[b + 1])
                bins.append(float(S.dice(S.swap(cmT, Tp, H, m)).mean() - S.dice(cmT).mean()))
            rec["outside_gain_by_conf"] = bins
        st = []
        if ds == "brats":
            glab, gn = ndimage.label(regions(gt)[0], structure=np.ones((3, 3, 3), bool))
            gs = np.bincount(glab.ravel()) if gn else []
            for i in range(1, gn + 1):
                if gs[i] >= 100:
                    m = glab == i
                    st.append({"cls": 0, "vox": int(gs[i]), "L_rec": float((L[m] > 0).mean()), "H_rec": float((H[m] > 0).mean()), "T_rec": float((Tp[m] > 0).mean()),
                               "cov": float(cov[m].mean())})
        else:
            for c in range(1, k):
                m = gt == c
                if m.any():
                    st.append({"cls": c, "vox": int(m.sum()), "L_rec": float((L[m] == c).mean()), "H_rec": float((H[m] == c).mean()), "T_rec": float((Tp[m] == c).mean()),
                               "cov": float(cov[m].mean())})
        rec["structures"] = st
        out["heavies"][hk] = rec
    return out


def cp_upper(k, n, level=0.95):
    return 1.0 if k >= n else float(stats.beta.ppf(level, k + 1, n - k))


def summarize(ds, res):
    out = {"ds": ds, "cases": len(res), "heavies": {}}
    for hk in dict.fromkeys(h for r in res for h in r["heavies"]):
        R = [r["heavies"][hk] for r in res if hk in r["heavies"]]
        if not R:
            continue
        Tm, Hm, Xm, Rm, Bm = (np.array([np.mean(h[key]) for h in R]) for key in ("T_dice", "H_dice", "X_dice", "R_dice", "B_dice"))
        outside, rim, core, bound = Xm - Tm, Rm - Xm, Hm - Rm, Bm - Tm
        st = [s for h in R for s in h["structures"]]
        missed = [s for s in st if s["L_rec"] < 0.5]
        n, kk = len(bound), int((bound > 0.005).sum())
        out["heavies"][hk] = {
            "version": R[0].get("version"), "delta": float((Tm - Hm).mean()), "outside_mean": float(outside.mean()), "outside_median": float(np.median(outside)), "outside_max": float(outside.max()),
            "rim_mean": float(rim.mean()), "core_mean": float(core.mean()), "bound_mean": float(bound.mean()), "bound_median": float(np.median(bound)),
            "bound_max": float(bound.max()), "bound_over_0.5pt": kk, "bound_over_0.5pt_share": kk / n, "bound_over_0.5pt_cp95": cp_upper(kk, n),
            "cov_frac": float(np.mean([h["cov_frac"] for h in R])), "cov_fg_frac": float(np.mean([h["cov_fg_frac"] for h in R])),
            "missed_structures": len(missed), "missed_covered_90": sum(1 for s in missed if s["cov"] >= 0.9),
            "per_case": {"outside": outside.tolist(), "rim": rim.tolist(), "core": core.tolist(), "bound": bound.tolist()},
            "structures": [{k2: s[k2] for k2 in ("cls", "vox", "L_rec", "T_rec", "H_rec", "cov")} for s in st]}
    return out


def run_audit(ds, workers=16, log=print):
    spec = spec_for(ds, HEAVIES[0])
    wins, locks, geo = {}, {}, {}
    for hk in T.load(ds).triage.heavies:
        # headline version v1.2 where it has its own test run (its lock: fit12 select), else v1 (identical selection)
        p12 = T.paths(ds)["root"] / "test12" / hk / "test_rows_windows.jsonl"
        p = p12 if p12.exists() else T.paths(ds)["root"] / "test" / hk / "test_rows_windows.jsonl"
        if p.exists():
            wins[hk] = {r["case"]: r for r in read_jsonl(p)}
            if p == p12:
                sel = json.loads((T.paths(ds)["root"] / "fit12" / hk / "select.json").read_text())["selected"]
                locks[hk] = {**sel, "tag": f"triage_{hk}_v12", "version": "v1.2"}
            else:
                locks[hk] = {**lock_entry(ds, hk)["selected"], "version": "v1"}
            geo[hk] = (props_for(ds, hk, workers, log), plans_for(ds, hk))
    jobs = [(ds, c["case"], c, {hk: (geo[hk][0][c["case"]], geo[hk][1]) for hk in geo}, spec["floors"],
             {hk: wins[hk][c["case"]] for hk in wins if c["case"] in wins[hk]}, locks) for c in spec["cases"]]
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(case_job, jobs):
            res.append(r)
    write_json(out_dir(ds) / "audit_test.json", res)
    summ = summarize(ds, res)
    write_json(out_dir(ds) / "summary_test.json", summ)
    for hk, s in summ["heavies"].items():
        log(f"robust {ds}/{hk}: delta {s['delta'] * 100:+.3f} pts = outside {-s['outside_mean'] * 100:+.3f} rim {-s['rim_mean'] * 100:+.3f} core {-s['core_mean'] * 100:+.3f}; "
            f"bound mean {s['bound_mean'] * 100:.3f} pts, >0.5 pt in {s['bound_over_0.5pt']}/{len(res)} (95% CP upper {s['bound_over_0.5pt_cp95']:.3f}); "
            f"missed structures {s['missed_structures']}, of which >=90% in windows {s['missed_covered_90']}")
    return summ


if __name__ == "__main__":
    run_audit(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
