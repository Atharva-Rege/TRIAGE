"""Cross-dataset confirmatory tests of the frozen TRIAGE v1.2 operating points (2026-11-25), same pattern as triage/external.py (FLARE22).
  amos2totalseg: AMOS lock (AMOS scout + AMOS nnU-Net / U-Mamba) on the TotalSegmentator test split.
  totalseg2amos: TotalSeg lock (TotalSeg scout + TotalSeg nnU-Net / U-Mamba) on the AMOS test split (CT).
Pre-registrations: results/external/<test>/PLAN.md (sha256 in PLAN.sha256). Nothing here is fitted on the target cohort.
Run: `python -I scripts/ext_launch.py triage.external_cross <test> <step> ...`
Steps: prep | scout | run <heavy> | tta <heavy> | evaluate | report"""
import json
import subprocess
import sys
import time

import numpy as np

from scout import config as C

GPU = 0
HEAVIES = ("nnunet_3d_fullres", "umamba_bot")
# common evaluation space = AMOS class indices of the 12 organs shared by both label sets
# (1 spleen, 2 right kidney, 3 left kidney, 4 gallbladder, 5 esophagus, 6 liver, 7 stomach, 10 pancreas, 11 right adrenal, 12 left adrenal,
#  13 duodenum, 14 urinary bladder). AMOS 8 aorta, 9 postcava, 15 prostate/uterus have no TotalSeg-505 counterpart (TotalSeg 22 prostate is
#  excluded too: AMOS 15 also covers uterus).
COMMON = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]
NAMES = ["spleen", "right_kidney", "left_kidney", "gallbladder", "esophagus", "liver", "stomach", "pancreas", "right_adrenal", "left_adrenal",
         "duodenum", "bladder"]
# TotalSeg-505 index -> common (AMOS) index; kidney cysts (23 left, 24 right) are merged into the kidney of the same side
TS_TO_COMMON = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 7, 7: 10, 8: 11, 9: 12, 15: 5, 19: 13, 21: 14, 23: 3, 24: 2}
AMOS_TO_COMMON = {c: c for c in COMMON}
AMOS_TO_TS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 15, 6: 5, 7: 6, 10: 7, 11: 8, 12: 9, 13: 19, 14: 21}

TESTS = {
    "amos2totalseg": {
        "src": "amos", "tgt": "totalseg", "orient": "LAS", "n_classes": 16, "seed": 20261126,
        "ref_lut": TS_TO_COMMON, "pred_lut": AMOS_TO_COMMON, "worker_gt": "common",
        "order": ("s0951 s0735 s0119 s1195 s0802 s1121 s1192 s1347 s1355 s0440 s1322 s0423 s1276 s1422 s1119 s1152 s1184 s1249 s1429 s1415 "
                  "s1426 s1423 s1377 s0561 s1240 s0470 s1051 s0543 s1053 s1421 s0482 s0505 s1212 s1414 s0230 s0311 s0499 s0994 s1413 s0468 "
                  "s1112 s0753 s1411 s0459 s1075 s0040 s0308 s0907 s0291 s1096 s0013 s0029 s0684 s0236 s1176 s1425 s1427 s0295 s0829 s0235 "
                  "s0450 s0244 s1412 s1357 s0038 s0441 s1420 s1428 s0933 s0673 s0667 s1418 s1057 s0687 s1094 s1323 s1424 s1248 s1174 s0923 "
                  "s1386").split(),
    },
    "totalseg2amos": {
        "src": "totalseg", "tgt": "amos", "orient": "RAS", "n_classes": 25, "seed": 20261127,
        "ref_lut": AMOS_TO_COMMON, "pred_lut": TS_TO_COMMON, "worker_gt": "ts",
        "order": [f"amos_{i}" for i in (
            "0368 0333 0377 0289 0257 0339 0087 0325 0372 0385 0365 0208 0258 0309 0323 0085 0364 0233 0304 0191 0070 0278 0073 0123 0316 "
            "0313 0194 0357 0292 0117 0029 0120 0219 0022 0206 0290 0308 0108 0293 0250 0287 0283 0061 0326 0202 0200 0280 0013 0106 0155 "
            "0342 0051 0346 0140 0311 0207 0223 0032 0167 0244 0373 0328 0157 0363 0174 0056 0041 0008 0176 0238 0018 0112 0409 0128 0034 "
            "0318 0310 0334 0352 0218 0204 0228 0189 0344 0284 0203 0090 0247 0040 0397 0150 0216 0144 0399 0356 0255 0063 0286 0132 0136").split()],
    },
}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


class Test:
    def __init__(self, name):
        self.name = name
        self.__dict__.update(TESTS[name])
        self.DATA = C.ROOT / "data" / "external" / name
        self.OUT = C.ROOT / "results" / "external" / name

    def image(self, cid):
        return self.DATA / "images" / f"{cid}_0000.nii.gz"

    def ref(self, cid):
        return self.DATA / "labels_common" / f"{cid}.nii.gz"

    def gt_worker(self, cid):
        return self.ref(cid) if self.worker_gt == "common" else self.DATA / "labels_ts" / f"{cid}.nii.gz"

    def scout_dir(self):
        return self.DATA / "scout"

    def meta(self, cid):
        return json.loads((self.scout_dir() / f"{cid}.json").read_text())

    def heavy_dir(self, heavy):
        return self.OUT / heavy


def lut_of(m, n=256):
    lut = np.zeros(n, np.uint8)
    for a, b in m.items():
        lut[a] = b
    return lut


def _prep_one(args):
    """Reorient (lossless axis flip + affine update, no resampling) to the orientation of the scout's training data; map labels."""
    import nibabel as nib
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

    name, cid = args
    t = Test(name)
    idx = json.loads((C.ROOT / "data" / "index" / f"{t.tgt}.json").read_text())["cases"][cid]

    def reo(img):
        r = img.as_reoriented(ornt_transform(io_orientation(img.affine), axcodes2ornt(t.orient)))
        if "".join(nib.aff2axcodes(r.affine)) != t.orient:
            raise RuntimeError(f"{cid}: reorientation failed")
        return r

    if not t.image(cid).exists():
        img = nib.load(idx["images"][0])
        arr = np.asanyarray(img.dataobj)
        a16 = np.rint(arr).astype(np.int16)
        if not np.array_equal(a16, arr):
            raise ValueError(f"{cid}: image values are not int16-exact")
        hdr = img.header.copy()
        hdr.set_data_dtype(np.int16)
        hdr.set_slope_inter(1.0, 0.0)
        r = reo(nib.Nifti1Image(a16, img.affine, hdr))
        tmp = t.image(cid).with_name("." + t.image(cid).name)
        nib.save(r, str(tmp))
        tmp.rename(t.image(cid))
    m = nib.load(idx["label"])
    lab = np.asarray(m.dataobj).astype(np.int64)
    u = set(np.unique(lab).tolist())
    nmax = 25 if t.tgt == "totalseg" else 16
    if not u <= set(range(nmax)):
        raise ValueError(f"{cid}: unexpected labels {u}")
    outs = [(t.ref(cid), lut_of(t.ref_lut))]
    if t.worker_gt == "ts":
        outs.append((t.gt_worker(cid), lut_of(AMOS_TO_TS)))
    for p, lut in outs:
        if p.exists():
            continue
        o = nib.Nifti1Image(lut[lab], m.affine, m.header)
        o.set_data_dtype(np.uint8)
        o = reo(o)
        nib.save(o, str(p))
    return cid


def prep(t):
    from concurrent.futures import ProcessPoolExecutor

    for d in ("images", "labels_common", "labels_ts" if t.worker_gt == "ts" else "images"):
        (t.DATA / d).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(12) as ex:
        list(ex.map(_prep_one, [(t.name, c) for c in t.order]))
    log(f"prep {t.name}: {len(t.order)} images reoriented to {t.orient}, labels mapped to the common (AMOS-index) space")


def scout(t):
    """Light stage with the source scout, exactly as triage/external.py (CPU preprocessing, float16 logits, source temperature)."""
    import torch

    from scout.data.preprocess import crop_box, to_scout_grid
    from scout.io import load_multichannel, lr_axis, write_json
    from scout.readout import probs_from_logits
    from triage.light import load_light

    ds = t.src
    cfg = C.load(ds)
    d = t.scout_dir()
    d.mkdir(parents=True, exist_ok=True)
    model, temp, norm = load_light(ds, cfg, "mamba")
    n = int(cfg.grids.scout)
    for cid in t.order:
        if (d / f"{cid}.json").exists() and (d / f"{cid}.npy").exists():
            continue
        t0 = time.time()
        vol = load_multichannel([str(t.image(cid))])
        lo, hi = crop_box(vol.data, ds, cfg)
        img, grid = to_scout_grid(torch.from_numpy(vol.data), lo, hi, n, ds, norm)
        x = torch.from_numpy(img.numpy().astype(np.float16).astype(np.float32))[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        z = o["logits"][0].float().cpu().numpy().astype(np.float16)
        P = probs_from_logits(torch.from_numpy(z.astype(np.float32)), ds, temp).numpy().astype(np.float16)
        np.save(d / f"{cid}.npy", P)
        meta = {"case": cid, "native_shape": list(vol.shape), "spacing": vol.spacing.tolist(), "perm": list(vol.perm),
                "affine": np.asarray(vol.affine).tolist(), "lr_axis": lr_axis(vol.affine, vol.perm), "crop_lo": lo.tolist(), "crop_hi": hi.tolist(),
                "scout_grid": grid.to_dict(), "temperature": temp}
        write_json(d / f"{cid}.json", meta)
        log(f"scout {cid}: shape {list(vol.shape)} crop {lo.tolist()}-{hi.tolist()} {time.time() - t0:.1f}s")
    log("scout: done")


def floors(t):
    from scout.data.preprocess import load_meta
    from scout.data.splits import load_splits
    from triage import config as T
    from triage.gain import class_floors

    cfg = T.load(t.src)
    return class_floors([load_meta(cfg, c) for c in load_splits(t.src, cfg)["train"]], t.src, float(cfg.triage.sim.floor_percentile))


def run(t, heavy, n=None):
    """TRIAGE at the locked source v1.2 point, project heavy worker mode 'test' (same spec as triage.external.run / triage.test12)."""
    from triage.envs import env_python
    from triage import config as T
    from triage.fit import fit_dir
    from triage.heavy.run import heavy_env
    from triage.pipeline import META_KEYS
    from triage.test12 import check12, v12_entry

    ds = t.src
    cfg = T.load(ds)
    rec, sel = check12(ds, heavy)
    taper = float(sel["taper"])
    lams = json.loads((fit_dir(ds, heavy) / "fit_spec.json").read_text())["lambdas"][str(taper)]
    if abs(float(lams[int(sel["lam_i"])]) - float(sel["lam"])) > 1e-12 * max(1.0, abs(float(sel["lam"]))):
        raise RuntimeError("lambda index does not match the fit grid")
    h = cfg.triage.heavies[heavy]
    d = t.heavy_dir(heavy)
    d.mkdir(parents=True, exist_ok=True)
    ids = t.order[: int(n) if n else None]
    fl = floors(t)
    spec = {"mode": "test", "ds": ds, "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(d / "test_rows.jsonl"), "router": str(cfg.triage.test.router), "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step),
            "k_max": int(cfg.triage.fit.k_max), "tapers": [taper], "lambdas": {str(taper): lams},
            "kappas": [float(sel["kappa"])], "betas": [float(sel["beta"])], "check_cpu_export": False,
            "n_classes": t.n_classes, "floors": fl.tolist(),
            "save": {"taper": taper, "lam_i": int(sel["lam_i"]), "kappa": float(sel["kappa"]), "beta": float(sel["beta"]), "dir": str(d / "pred_triage")},
            "cases": [{"case": c, "images": [str(t.image(c))], "gt": str(t.gt_worker(c)), "light": str(t.scout_dir() / f"{c}.npy"),
                       "meta": {k: t.meta(c)[k] for k in META_KEYS}, "phi": [1.0] * len(fl)} for c in ids]}
    sp = d / "test_spec.json"
    sp.write_text(json.dumps(spec))
    lock = "results/triage/locks/v12.json" if ds == "amos" else f"results/triage/locks/v12_{ds}_{heavy}.json"
    (d / "lock_used.json").write_text(json.dumps({"lock": lock, "created": rec["created"], "selected": sel}, indent=1))
    log(f"run {t.name}/{heavy}: {len(ids)} cases on GPU {GPU}, tau {taper} kappa {sel['kappa']:g} beta {sel['beta']:g} lambda {sel['lam']:.4g} (index {sel['lam_i']})")
    env = heavy_env(ds, heavy, GPU, cfg)
    rc = subprocess.run([env_python(h.env), "-I", str(C.ROOT / "scripts" / "ext_launch.py"), "triage.heavy.worker", str(sp)], env=env, cwd=str(t.OUT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    log(f"run {t.name}/{heavy}: done")


def tta(t, heavy, setting="tta1_s0.5", n=None):
    """Heavy comparator: the source heavy's own nnU-Net predictor, 8-fold mirroring, step 0.5 (same command as triage.external.tta)."""
    import os

    from triage.envs import env_python, nnunet_env
    from triage import config as T

    ds = t.src
    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    b = C.load_baselines()[h.root]
    mirror, step = {"tta1_s0.5": (1, 0.5), "tta0_s0.5": (0, 0.5)}[setting]
    ids = t.order[: int(n) if n else None]
    out = t.heavy_dir(heavy) / f"pred_{setting}"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (out / f"{c}.nii.gz").exists()]
    if not todo:
        log(f"tta {t.name}/{heavy}/{setting}: present")
        return
    inp = t.heavy_dir(heavy) / f"_input_{setting}"
    if inp.exists():
        for f in inp.iterdir():
            f.unlink()
    inp.mkdir(parents=True, exist_ok=True)
    for c in todo:
        os.symlink(t.image(c), inp / f"{c}_0000.nii.gz")
    env = nnunet_env(h.root, C.paths(ds)[h.root], GPU, False)
    cmd = [env_python(b.env), "-I", str(C.ROOT / "scripts" / "ext_launch.py"), "triage.heavy.launch", b.entry_points.predict, "-i", str(inp), "-o", str(out),
           "-d", str(b.dataset_ids[ds]), "-c", str(h.configuration), "-f", str(int(h.fold)), "-tr", str(h.trainer), "-step_size", str(step), "-npp", "3", "-nps", "3"]
    if not mirror:
        cmd.append("--disable_tta")
    t0 = time.time()
    log(f"tta {t.name}/{heavy}/{setting}: {len(todo)} cases: {' '.join(cmd[4:])}")
    if subprocess.run(cmd, env=env, cwd=str(t.OUT)).returncode != 0:
        raise RuntimeError(f"predict failed: {heavy} {setting}")
    (out / "_wall.json").write_text(json.dumps({"seconds": time.time() - t0, "cases": len(todo), "mirror": mirror, "step": step}))
    log(f"tta {t.name}/{heavy}/{setting}: done in {time.time() - t0:.0f}s")


def case_scores(pr, gt, vox_ml):
    """pr, gt in the common space. Returns per-class Dice (NaN if absent from the reference), primary and secondary endpoints."""
    dc, absent_fp, absent_fp_vox, conv = [], 0, 0, []
    big = []
    for c in COMMON:
        a, b = pr == c, gt == c
        na, nb = int(a.sum()), int(b.sum())
        if nb == 0:
            dc.append(float("nan"))
            conv.append(1.0 if na == 0 else 0.0)
            if na:
                absent_fp += 1
                absent_fp_vox += na
            continue
        v = 2.0 * int((a & b).sum()) / (na + nb)
        dc.append(v)
        conv.append(v)
        if nb * vox_ml >= 1.0:
            big.append(v)
    pres = [v for v in dc if v == v]
    return {"mean_dice": float(np.mean(pres)), "n_present": len(pres), "mean_dice_ge1ml": float(np.mean(big)) if big else float("nan"),
            "mean_dice_all12_convention": float(np.mean(conv)), "absent_fp_classes": absent_fp, "absent_fp_voxels": absent_fp_vox, "dice": dc}


def _eval_one(args):
    import nibabel as nib

    name, cid, p = args
    t = Test(name)
    pi, gi = nib.load(str(p)), nib.load(str(t.ref(cid)))
    pr, gt = np.asarray(pi.dataobj).astype(np.int64), np.asarray(gi.dataobj).astype(np.int64)
    if pr.shape != gt.shape or not np.allclose(pi.affine, gi.affine, atol=1e-3):
        raise ValueError(f"{cid}: prediction geometry differs from label ({pr.shape} vs {gt.shape})")
    pr = lut_of(t.pred_lut)[pr]
    vox_ml = float(np.prod(gi.header.get_zooms()[:3])) / 1000.0
    return case_scores(pr, gt, vox_ml)


def methods(t):
    return {f"{h}/{m}": t.heavy_dir(h) / f"pred_{m}" for h in HEAVIES for m in ("triage", "tta1_s0.5")}


def scout_alone(t, heavy):
    """Scout-only Dice from the worker's K=0 row (scout prediction exported at heavy resolution), present classes only."""
    from scout.io import read_jsonl

    f = t.heavy_dir(heavy) / "test_rows.jsonl"
    if not f.exists():
        return {}
    out = {}
    for r in read_jsonl(f):
        if r.get("k") != 0 or r["case"] in out:
            continue
        out[r["case"]] = r["dice"]
    return out


def evaluate(t):
    import csv
    from concurrent.futures import ProcessPoolExecutor

    from scout.io import read_jsonl

    rows = []
    for key, d in methods(t).items():
        heavy, m = key.split("/")
        cases = [c for c in t.order if (d / f"{c}.nii.gz").exists()]
        if not cases:
            continue
        with ProcessPoolExecutor(8) as ex:
            res = list(ex.map(_eval_one, [(t.name, c, d / f"{c}.nii.gz") for c in cases]))
        wf = t.heavy_dir(heavy) / "test_rows_windows.jsonl"
        wins = {w["case"]: w for w in read_jsonl(wf) if "case" in w} if wf.exists() else {}
        for c, r in zip(cases, res):
            w = wins.get(c, {})
            passes = w.get("saved_passes") if m == "triage" else w.get("default_passes")
            rows.append({"case": c, "heavy": heavy, "method": m, "mean_dice": r["mean_dice"], "n_present": r["n_present"],
                         "mean_dice_ge1ml": r["mean_dice_ge1ml"], "mean_dice_all12_convention": r["mean_dice_all12_convention"],
                         "absent_fp_classes": r["absent_fp_classes"], "absent_fp_voxels": r["absent_fp_voxels"], "passes": passes,
                         "acc_device": w.get("acc_device") if m == "triage" else None,
                         **{f"dice_{n}": v for n, v in zip(NAMES, r["dice"])}})
    with open(t.OUT / "per_volume.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    for key in methods(t):
        heavy, m = key.split("/")
        r = [x for x in rows if x["heavy"] == heavy and x["method"] == m]
        if r:
            log(f"evaluate {t.name} {key}: {len(r)} cases, mean Dice {np.mean([x['mean_dice'] for x in r]):.4f}")
    return rows


def report(t):
    import csv

    from triage.test import bootstrap, holm

    rows = list(csv.DictReader(open(t.OUT / "per_volume.csv")))
    by = {}
    for r in rows:
        by.setdefault((r["heavy"], r["method"]), {})[r["case"]] = r
    fl = lambda v: float(v) if v not in ("", "None", "nan") else float("nan")
    res, ps = {}, []
    for h in HEAVIES:
        a, b = by.get((h, "triage"), {}), by.get((h, "tta1_s0.5"), {})
        cases = [c for c in t.order if c in a and c in b]
        if not cases:
            continue
        x = np.array([fl(a[c]["mean_dice"]) - fl(b[c]["mean_dice"]) for c in cases])
        lo, hi, p = bootstrap(x, 5000, 0, 0.005)
        num = lambda d, k: [fl(d[c][k]) for c in cases if d[c][k] not in ("", "None")]
        e = {"cases": len(cases), "case_ids": cases, "triage_dice": float(np.mean([fl(a[c]["mean_dice"]) for c in cases])),
             "heavy_tta_dice": float(np.mean([fl(b[c]["mean_dice"]) for c in cases])), "mean_diff": float(x.mean()), "ci95": [lo, hi],
             "p_one_sided": p, "median_diff": float(np.median(x)), "triage_passes_mean": float(np.mean(num(a, "passes"))),
             "heavy_tta_passes_mean": float(np.mean(num(b, "passes")))}
        e["passes_ratio"] = e["heavy_tta_passes_mean"] / e["triage_passes_mean"]
        # secondary, descriptive
        sec = {}
        for k in ("mean_dice_ge1ml", "mean_dice_all12_convention"):
            xa = np.array([fl(a[c][k]) for c in cases])
            xb = np.array([fl(b[c][k]) for c in cases])
            ok = ~(np.isnan(xa) | np.isnan(xb))
            sec[k] = {"cases": int(ok.sum()), "triage": float(xa[ok].mean()), "heavy_tta": float(xb[ok].mean()), "mean_diff": float((xa - xb)[ok].mean())}
        sec["absent_fp_classes_mean"] = {"triage": float(np.mean(num(a, "absent_fp_classes"))), "heavy_tta": float(np.mean(num(b, "absent_fp_classes")))}
        pc = {}
        for n in NAMES:
            k = f"dice_{n}"
            pr = [(fl(a[c][k]), fl(b[c][k])) for c in cases if not np.isnan(fl(a[c][k]))]
            if pr:
                pc[n] = {"cases": len(pr), "triage": float(np.mean([u for u, _ in pr])), "heavy_tta": float(np.mean([v for _, v in pr])),
                         "diff": float(np.mean([u - v for u, v in pr]))}
        sec["per_class"] = pc
        sa = scout_alone(t, h)
        if sa:
            vals = []
            for c in cases:
                if c not in sa:
                    continue
                pres = [i for i, n in enumerate(NAMES) if not np.isnan(fl(a[c][f"dice_{n}"]))]
                ci = [COMMON[i] if t.worker_gt == "common" else AMOS_TO_TS[COMMON[i]] for i in pres]
                vals.append(float(np.mean([sa[c][k - 1] for k in ci])))
            sec["scout_alone_dice"] = {"cases": len(vals), "mean": float(np.mean(vals))}
        dev = [a[c].get("acc_device") for c in cases]
        sec["triage_acc_device_counts"] = {str(k): dev.count(k) for k in set(dev)}
        e["secondary"] = sec
        res[h] = e
        ps.append(p)
    for h, q in zip(res, holm(ps)):
        res[h]["p_holm"] = q
        res[h]["H1_ext_pass"] = bool(q < 0.025)
    out = {"test": t.name, "source_lock": t.src, "target_cohort": f"{t.tgt} test split", "plan": f"results/external/{t.name}/PLAN.md",
           "plan_sha256": (t.OUT / "PLAN.sha256").read_text().split()[0],
           "endpoint": "per-volume mean Dice over the mapped (shared) classes present in the reference", "margin": 0.005, "bootstrap": 5000, "seed": 0,
           "alpha": 0.025, "holm_over": list(res), "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "heavies": res}
    (t.OUT / "summary.json").write_text(json.dumps(out, indent=1))
    for h, e in res.items():
        s = e["secondary"]
        log(f"report {t.name}/{h}: n {e['cases']} TRIAGE {e['triage_dice']:.4f} vs heavy TTA {e['heavy_tta_dice']:.4f}, diff {e['mean_diff']*100:+.2f} pts "
            f"[{e['ci95'][0]*100:+.2f}, {e['ci95'][1]*100:+.2f}], p {e['p_one_sided']:.4f}, Holm {e['p_holm']:.4f} -> {'PASS' if e['H1_ext_pass'] else 'FAIL'}; "
            f"median {e['median_diff']*100:+.2f}; passes {e['triage_passes_mean']:.1f} vs {e['heavy_tta_passes_mean']:.0f}; "
            f"scout {s.get('scout_alone_dice', {}).get('mean')}")
    return out


if __name__ == "__main__":
    t = Test(sys.argv[1])
    step = sys.argv[2]
    {"prep": prep, "scout": scout, "run": run, "tta": tta, "evaluate": evaluate, "report": report}[step](t, *sys.argv[3:])
