import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scout.data.index import load_index
from scout.data.preprocess import load_meta
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from triage import config as T
from triage.fit import fit_dir
from triage.sim import Confusion, case_inputs


def class_dice(conf):
    tp, fp, fn = conf.c[:, 0].astype(np.float64), conf.c[:, 1], conf.c[:, 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)


def heavy_job(args):
    ds, heavy, cid = args
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    _, gt, hv = case_inputs(ds, cfg, idx, cid, heavy)
    k = 4 if ds == "brats" else len(idx["classes"])
    return cid, class_dice(Confusion(gt, hv, ds, k)).tolist()


def presence(ds, cfg, cid, n):
    v = np.asarray(load_meta(cfg, cid)["class_voxels"])
    v = v[1:] if len(v) == n + 1 else v
    return v[:n] > 0


def scores(D, P):
    return float(D[P].mean()) if P.any() else 1.0, int((~P & (D < 0.5)).sum())


def select12(ds, heavy, workers=8, log=print):
    cfg = T.load(ds)
    tol = float(cfg.triage.fit.tolerance)
    ids = load_splits(ds, cfg)["val"]
    rows = {}
    for r in read_jsonl(fit_dir(ds, heavy) / "fit_rows.jsonl"):
        rows[(r["case"], r["taper"], r["lam_i"], r["kappa"], r["beta"])] = r
    cases = sorted({k[0] for k in rows} & set(ids))
    with ProcessPoolExecutor(workers) as ex:
        hd = dict(ex.map(heavy_job, [(ds, heavy, c) for c in cases]))
    H = np.array([hd[c] for c in cases])
    P = np.stack([presence(ds, cfg, c, H.shape[1]) for c in cases])
    h_pres, h_afp = scores(H, P)
    curves = {}
    for taper, li, kappa, beta in sorted({k[1:] for k in rows}):
        per = [rows.get((c, taper, li, kappa, beta)) for c in cases]
        if any(p is None for p in per):
            continue
        D = np.array([p["dice"] for p in per])
        pres, afp = scores(D, P)
        e = {"lam": per[0]["lam"], "lam_i": li, "present_dice": pres, "present_delta": pres - h_pres, "afp": afp,
             "mean_delta": float((D.mean(1) - H.mean(1)).mean()), "passes": float(np.mean([p["passes"] for p in per])),
             "windows": float(np.mean([p["k"] for p in per]))}
        curves.setdefault((taper, kappa, beta), []).append(e)
    best = None
    for (taper, kappa, beta), cur in curves.items():
        cur.sort(key=lambda e: -e["lam"])
        ok = [e["present_delta"] >= tol and e["afp"] <= h_afp for e in cur]
        star = next((e for i, e in enumerate(cur) if all(ok[i:])), None)
        if star is None:
            continue
        cand = {"taper": taper, "kappa": kappa, "beta": beta, **star}
        if best is None or (cand["passes"], -cand["present_delta"]) < (best["passes"], -best["present_delta"]):
            best = cand
    out = {"ds": ds, "heavy": heavy, "rule": "A+ stable: present-class Dice >= heavy + tol and absent-class FP <= heavy, for lambda* and every smaller lambda",
           "tolerance": tol, "cases": len(cases), "heavy_present_dice": h_pres, "heavy_afp": h_afp, "absent_pairs": int((~P).sum()), "selected": best}
    d = T.paths(ds)["root"] / "fit12" / heavy
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "select.json", out)
    if best is None:
        log(f"fit12 {ds}/{heavy}: no setting meets A+")
    else:
        log(f"fit12 {ds}/{heavy}: tau {best['taper']} kappa {best['kappa']:g} beta {best['beta']:g} lambda {best['lam']:.3g} (index {best['lam_i']}): "
            f"{best['windows']:.1f} windows, {best['passes']:.1f} passes, present delta {best['present_delta']:+.4f}, AFP {best['afp']} vs heavy {h_afp}, "
            f"mean delta {best['mean_delta']:+.4f}")
    return out


def power_v1(ds, heavy, margin=0.005, log=print):
    from triage.lock import lock_entry, lock_path

    cfg = T.load(ds)
    ids = set(load_splits(ds, cfg)["val"])
    sel = lock_entry(ds, heavy)["selected"] if lock_path(ds, heavy).exists() else None
    if sel is None:
        log(f"power {ds}/{heavy}: no v1 lock")
        return None
    key = (float(sel["taper"]), int(sel["lam_i"]), float(sel["kappa"]), float(sel["beta"]))
    rows = {r["case"]: r for r in read_jsonl(fit_dir(ds, heavy) / "fit_rows.jsonl")
            if (r["taper"], r["lam_i"], r["kappa"], r["beta"]) == key and r["case"] in ids}
    d_h = {x["case"]: x["D_H"] for x in read_jsonl(T.paths(ds)["sim"] / heavy / "cases.jsonl")}
    x = np.array([rows[c]["mean_dice"] - d_h[c] for c in sorted(rows)])
    sd = float(x.std(ddof=1))
    n_test = len(load_splits(ds, cfg)["test"])
    out = {"ds": ds, "heavy": heavy, "val_cases": len(x), "sd": sd, "n_required": float((1.96 * sd / margin) ** 2), "n_test": n_test,
           "underpowered": bool(n_test < (1.96 * sd / margin) ** 2)}
    d = T.paths(ds)["root"] / "fit12" / heavy
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "power.json", out)
    log(f"power {ds}/{heavy}: val SD {sd:.4f}, n required {out['n_required']:.0f}, test n {n_test}, underpowered {out['underpowered']}")
    return out


def lock12(ds, heavy, log=print):
    import time

    from scout import config as C
    from triage.lock import code_sha, plan_gates_sha, sha

    out = C.ROOT / "results" / "triage" / "locks" / f"v12_{ds}_{heavy}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; the v1.2 lock is written once")
    p = T.paths(ds)["root"] / "fit12" / heavy / "select.json"
    d = __import__("json").loads(p.read_text())
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "version": "v1.2 (PLAN 4c.10, fit objective A+)",
           "plan_gates_sha256": plan_gates_sha(), "code_sha256": code_sha(), "config_sha256": sha(C.CONFIG_DIR / "triage.yaml"),
           "pairs": {ds: {heavy: {"selected": d["selected"], "select_sha256": sha(p), "fit_rows_sha256": sha(fit_dir(ds, heavy) / "fit_rows.jsonl")}}}}
    write_json(out, rec)
    log(f"lock12 {ds}/{heavy}: written {out}")
    return rec


if __name__ == "__main__":
    what = sys.argv[3] if len(sys.argv) > 3 else "select"
    {"select": select12, "power": power_v1, "lock": lock12}[what](sys.argv[1], sys.argv[2])
