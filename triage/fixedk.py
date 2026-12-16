"""PLAN 4c.7 (pre-registered 2026-10-16): one price vs a fixed window count on TotalSegmentator test.

CPU paste simulator on the cached test outputs: every arm pastes the heavy model's default (TTA) labels into the scout's labels
along the same greedy window order (v1 test run at the lock's taper, `test/<heavy>/test_rows_windows.jsonl`), so arms differ
only in how many windows each scan gets. Cost in the simulator is windows (all arms paste the same heavy output).

Arms: P = v1 lock price; P0 = price 0.002; F(K) = K windows on every scan with K matched to P's mean (K and K+1 mixed at random
to match exactly); F(8), F(2), F(K_val) for the AMOS, BraTS and TotalSeg-val window counts at their locks. Unit: per-scan mean
Dice over the classes with our convention (both empty 1); also present-class Dice and absent-class false positives.

  python -m triage.fixedk totalseg            # writes results/triage/totalseg/fixedk/{cases.jsonl,report.json}
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import stats

from scout import config as C
from scout.data.index import load_index
from scout.io import load_nifti, read_jsonl, write_json
from triage import config as T
from triage.geometry import HeavyGeom, native_profile
from triage.knobs import knob_tag
from triage.lock import lock_entry
from triage.robust import plans_for, props_for, spec_for
from triage.sim import Confusion

HEAVIES = ("nnunet_3d_fullres", "umamba_bot")
NBOOT = 10000
Z_CUTS = (334.0, 469.0)  # mm, tertile cut points fixed in 4c.7 from the test headers


def out_dir(ds):
    return T.paths(ds)["root"] / "fixedk"


def case_job(args):
    ds, cid, sc, geo, wins, tapers, beta, n_classes = args
    meta = sc["meta"]
    gt = load_nifti(sc["gt"], dtype=np.uint8).data
    L = load_nifti(str(C.paths(ds)["results"] / "scout_only" / "predictions" / f"{cid}.nii.gz"), dtype=np.uint8).data
    img = nib.load(sc["images"][0])
    z_mm = float(img.shape[2] * img.header.get_zooms()[2])
    out = {"case": cid, "z_mm": z_mm, "present": [int(c) for c in range(1, n_classes) if (gt == c).any()], "heavies": {}}
    for hk, w in wins.items():
        pr, plans = geo[hk]
        geom = HeavyGeom(meta["native_shape"], meta["perm"], meta["affine"], plans["reader"], pr["bbox"], pr["crop_shape"], pr["spacing"], plans["spacing"],
                         plans["patch"], plans.get("grid", "nnunet"))
        H = load_nifti(str(C.paths(ds)["results"] / knob_tag(hk, "tta1_s0.5") / "predictions" / f"{cid}.nii.gz"), dtype=np.uint8).data
        cur, acc = L.copy(), np.zeros(gt.shape, np.float32)
        conf = Confusion(gt, cur, ds, n_classes)
        counts = [conf.c.copy().tolist()]
        for st in w["starts"]:
            sl, rho = native_profile(geom, tuple(st), tapers[hk])
            if rho.size:
                acc[sl] += rho
                new = np.where(acc[sl] > beta, H[sl], L[sl])
                conf.update(gt[sl], cur[sl], new)
                cur[sl] = new
            counts.append(conf.c.copy().tolist())
        out["heavies"][hk] = {"gains": w["gains"], "counts": counts, "heavy_counts": Confusion(gt, H, ds, n_classes).c.tolist()}
    return out


def run(ds, workers=16, log=print):
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    n_classes = len(idx["classes"])
    spec = spec_for(ds, HEAVIES[0])
    wins, tapers, geo = {}, {}, {}
    for hk in HEAVIES:
        p = T.paths(ds)["root"] / "test" / hk / "test_rows_windows.jsonl"
        if p.exists():
            wins[hk] = {r["case"]: r for r in read_jsonl(p)}
            tapers[hk] = lock_entry(ds, hk)["selected"]["taper"]
            geo[hk] = (props_for(ds, hk, workers, log), plans_for(ds, hk))
    beta = float(cfg.triage.sim.paste_beta)
    images = {c: idx["cases"][c]["images"] for c in (x["case"] for x in spec["cases"])}
    jobs = [(ds, c["case"], {**c, "images": images[c["case"]]}, {hk: (geo[hk][0][c["case"]], geo[hk][1]) for hk in geo}, {hk: wins[hk][c["case"]] for hk in wins},
             tapers, beta, n_classes) for c in spec["cases"]]
    d = out_dir(ds)
    d.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(case_job, jobs):
            res.append(r)
            if len(res) % 10 == 0:
                log(f"fixedk {ds}: {len(res)}/{len(jobs)} cases")
    with open(d / "cases.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    rep = analyse(ds, res)
    write_json(d / "report.json", rep)
    for hk, e in rep["heavies"].items():
        pr = e["primary"]
        log(f"fixedk {ds}/{hk}: P {e['arms']['P']['windows']:.2f} windows, d(P - F) {100 * pr['d']:+.3f} pts [{100 * pr['ci'][0]:+.3f}, {100 * pr['ci'][1]:+.3f}], "
            f"iso-quality pass ratio {e['iso_ratio']['ratio']} {e['iso_ratio']['ci']}; verdict {e['verdict']}")
    return rep


def dice_of(c):
    c = np.asarray(c, np.float64)
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)


def mixed_k(m, n, seed=0):
    """K and K+1 mixed at random so that the mean over n scans equals m exactly (up to 1/n)."""
    k = int(np.floor(m))
    extra = int(round((m - k) * n))
    ks = np.full(n, k)
    ks[np.random.default_rng(seed).permutation(n)[:extra]] += 1
    return ks


def boot_mean(x, n=NBOOT, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(x.mean()), [float(lo), float(hi)], float(min(p, 1.0))


def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, ps[k] * (len(keys) - i)))
        out[k] = run
    return out


def val_windows(hk):
    out = {}
    lk = json.loads((C.ROOT / "results" / "triage" / "lock.json").read_text())
    for ds in ("amos", "brats"):
        out[ds] = float(lk["pairs"][ds][hk]["selected"]["windows"])
    out["totalseg_val"] = float(lock_entry("totalseg", hk)["selected"]["windows"])
    return out


def analyse(ds, res):
    rep = {"ds": ds, "cases": len(res), "plan": "PLAN 4c.7", "heavies": {}}
    z = np.array([r["z_mm"] for r in res])
    organ = np.array([len(r["present"]) > 0 for r in res])
    npres = np.array([len(r["present"]) for r in res])
    tert = np.digitize(z, Z_CUTS)
    for hk in HEAVIES:
        R = [r["heavies"].get(hk) for r in res]
        if any(x is None for x in R):
            continue
        n = len(R)
        lens = np.array([len(x["counts"]) - 1 for x in R])  # windows available per scan (small scans have fewer than K_max)
        L = int(lens.max()) + 1
        pad = lambda c: list(c) + [c[-1]] * (L - len(c))
        D = np.array([dice_of(pad(x["counts"])) for x in R])  # scans x (K+1) x classes
        Dm = D.mean(2)  # mean Dice at each prefix length
        pres_mask = np.array([[c in r["present"] for c in range(1, D.shape[2] + 1)] for r in res])
        Dp = np.array([D[i][:, pres_mask[i]].mean(1) if pres_mask[i].any() else np.full(D.shape[1], np.nan) for i in range(n)])
        C_ = np.array([np.asarray(pad(x["counts"])) for x in R])
        afp = np.array([((C_[i][:, ~pres_mask[i], 1] > 0).sum(1)) for i in range(n)])  # absent classes with any predicted voxel
        Hd = np.array([dice_of(x["heavy_counts"]).mean() for x in R])
        kmax = D.shape[1] - 1
        lam = float(lock_entry(ds, hk)["selected"]["lam"])
        k_at = lambda price: np.array([min(sum(1 for g in x["gains"] if g >= price), l) for x, l in zip(R, lens)])
        kP = k_at(lam)
        def matched(target, seed=0):
            # K/K+1 mix whose mean after capping at each scan's available windows equals the target (pre-registered equal cost)
            m = target
            while np.minimum(mixed_k(m, n, seed), lens).mean() < target - 0.5 / n and m < kmax:
                m += 1.0 / n
            return mixed_k(m, n, seed)

        arms = {"P": kP, "P0": k_at(0.002), "F": matched(kP.mean()), "F8": np.full(n, min(8, kmax)), "F2": np.full(n, 2)}
        for name, m in val_windows(hk).items():
            arms[f"F_{name}"] = matched(m, seed=1)
        pick = lambda M, ks: M[np.arange(n), ks]
        e = {"lock_lam": lam, "arms": {}}
        arms = {a: np.minimum(ks, lens) for a, ks in arms.items()}  # a scan cannot take more windows than it has
        for a, ks in arms.items():
            dm, dp, fp = pick(Dm, ks), pick(Dp, ks), pick(afp, ks)
            e["arms"][a] = {"windows": float(ks.mean()), "dice": float(dm.mean()), "dice_organ": float(dm[organ].mean()), "present_dice": float(np.nanmean(dp)),
                            "absent_fp": int(fp.sum()), "below_heavy_1pt": int((dm < Hd - 0.01).sum())}
        dP, dF = pick(Dm, arms["P"]), pick(Dm, arms["F"])
        d = (dP - dF)[organ]
        mean, ci, p = boot_mean(d)
        e["primary"] = {"d": mean, "ci": ci, "p": p, "n": int(organ.sum())}
        sec = {}
        dd = dP - dF
        for t in range(3):
            m = organ & (tert == t)
            sec[f"T{t + 1}"] = dict(zip(("d", "ci", "p"), boot_mean(dd[m])), n=int(m.sum()))
        rng = np.random.default_rng(1)
        i1, i3 = np.where(organ & (tert == 0))[0], np.where(organ & (tert == 2))[0]
        bs = np.array([dd[rng.choice(i3, len(i3))].mean() - dd[rng.choice(i1, len(i1))].mean() for _ in range(NBOOT)])
        sec["T3_minus_T1"] = {"d": float(dd[i3].mean() - dd[i1].mean()), "ci": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
                              "p": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))}
        tail = ((dF < Hd - 0.01).astype(float) - (dP < Hd - 0.01).astype(float))[organ]
        sec["tail_F_minus_P"] = dict(zip(("d", "ci", "p"), boot_mean(tail)))
        sec["holm"] = holm({k: v["p"] for k, v in sec.items()})
        e["secondary"] = sec

        def iso(ix):
            target = Dm[ix, arms["P"][ix]].mean()
            means = Dm[ix].mean(0)
            ok = np.where(means >= target)[0]
            return (int(ok[0]) if ok.size else None), float(arms["P"][ix].mean())

        k0, wp = iso(np.where(organ)[0])
        ratios = []
        oi = np.where(organ)[0]
        for _ in range(2000):
            k, w = iso(rng.choice(oi, len(oi)))
            ratios.append(np.inf if k is None else k / w)
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        e["iso_ratio"] = {"k": k0, "p_windows": wp, "ratio": None if k0 is None else round(k0 / wp, 3), "ci": [float(lo), float(hi)],
                          "note": "smallest fixed K whose mean Dice over organ-bearing scans reaches P's, over P's mean windows"}
        e["spearman"] = {"windows_vs_z": list(map(float, stats.spearmanr(kP, z))), "windows_vs_organs": list(map(float, stats.spearmanr(kP, npres)))}
        e["totals"] = {"P_windows": int(kP.sum()), "F_windows": int(arms["F"].sum()),
                       "per_tertile": {f"T{t + 1}": {"P": int(kP[tert == t].sum()), "F": int(arms["F"][tert == t].sum())} for t in range(3)}}
        r = e["iso_ratio"]
        pos = (ci[0] > 0) or (r["ratio"] is not None and r["ratio"] >= 1.25 and r["ci"][0] > 1) or (sec["tail_F_minus_P"]["ci"][0] > 0)
        cis = [ci] + [v["ci"] for k, v in sec.items() if k != "holm"]
        neg = all(a <= 0 <= b for a, b in cis) and (r["ratio"] is not None and r["ratio"] < 1.1)
        e["verdict"] = "positive" if pos else "negative" if neg else "inconclusive"
        rep["heavies"][hk] = e
    return rep


def reanalyse(ds):
    res = list(read_jsonl(out_dir(ds) / "cases.jsonl"))
    rep = analyse(ds, res)
    write_json(out_dir(ds) / "report.json", rep)
    return rep


if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        r = reanalyse(sys.argv[2])
        for hk, e in r["heavies"].items():
            print(hk, json.dumps({k: e[k] for k in ("arms", "primary", "iso_ratio", "spearman", "verdict")}, indent=0))
            print(" secondary", json.dumps(e["secondary"]))
    else:
        run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
