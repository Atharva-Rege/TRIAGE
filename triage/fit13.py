import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from triage.envs import env_python
from scout import config as C
from scout.data.index import load_index
from scout.data.preprocess import load_meta
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from scout.timing import write_done
from triage import config as T
from triage.fit12 import heavy_job, presence, scores
from triage.gain import class_floors
from triage.heavy.run import heavy_env, pick_gpu, raw_images
from triage.knobs import knob_tag
from triage.lock import code_sha, plan_gates_sha, sha
from triage.pipeline import META_KEYS, write_light
from triage.test import bootstrap, case_dice

LOCKS = C.ROOT / "results" / "triage" / "locks"


def v13():
    return C.read_yaml("triage_v13.yaml")


def lambdas13():
    v = v13()
    return [float(v["lambda_start"]) * float(v["lambda_factor"]) ** j for j in range(int(v["lambda_points"]))] + [-1.0]


def d13(ds, heavy, what="fit13"):
    d = T.paths(ds)["root"] / what / heavy
    d.mkdir(parents=True, exist_ok=True)
    return d


def tag13(heavy):
    return f"triage_{heavy}_v13"


def spec13(ds, heavy, split, mode, out, save=None):
    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    f = cfg.triage.fit
    sp = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    ids = sp[split]
    floors = class_floors([load_meta(cfg, c) for c in sp["train"]], ds, float(cfg.triage.sim.floor_percentile))
    ld = write_light(ds, ids)
    v = v13()
    spec = {"mode": mode, "ds": ds, "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(out), "router": str(cfg.triage.run.router), "step": float(cfg.triage.step), "k_max": int(v["k_max"]), "stride": int(v["stride"]),
            "lambdas": lambdas13(), "kappas": [float(k) for k in f.kappas], "betas": [float(b) for b in f.betas],
            "n_classes": 4 if ds == "brats" else len(idx["classes"]), "floors": floors.tolist(),
            "cases": [{"case": c, "images": raw_images(ds, heavy, c, split, cfg), "gt": str(idx["cases"][c]["label"]), "light": str(ld / f"{c}.npy"),
                       "meta": {k: load_meta(cfg, c)[k] for k in META_KEYS}} for c in ids]}
    if save is not None:
        spec["save"] = save
    return cfg, h, ids, spec


def launch(ds, heavy, cfg, h, sp, gpu, log):
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")


def run13(ds, heavy, gpu=None, n_cases=None, log=print):
    d = d13(ds, heavy)
    cfg, h, ids, spec = spec13(ds, heavy, "val", "fit13", d / "fit_rows.jsonl")
    if n_cases:
        spec["cases"] = spec["cases"][: int(n_cases)]
    sp = d / "fit_spec.json"
    sp.write_text(json.dumps(spec))
    log(f"fit13 {ds}/{heavy}: {len(spec['cases'])} val cases, k_max {spec['k_max']}, {len(spec['lambdas'])} prices")
    launch(ds, heavy, cfg, h, sp, gpu, log)


def heavy_reference(ds, heavy, cases, workers=8):
    cfg = T.load(ds)
    with ProcessPoolExecutor(workers) as ex:
        hd = dict(ex.map(heavy_job, [(ds, heavy, c) for c in cases]))
    H = np.array([hd[c] for c in cases])
    P = np.stack([presence(ds, cfg, c, H.shape[1]) for c in cases])
    return H, P


def select13(ds, heavy, log=print):
    cfg = T.load(ds)
    tol = float(cfg.triage.fit.tolerance)
    ids = set(load_splits(ds, cfg)["val"])
    d = d13(ds, heavy)
    rows = {}
    for r in read_jsonl(d / "fit_rows.jsonl"):
        rows[(r["case"], r["lam_i"], r["kappa"], r["beta"])] = r
    cases = sorted({k[0] for k in rows} & ids)
    if len(cases) < len(ids):
        raise RuntimeError(f"select13 {ds}/{heavy}: {len(cases)} of {len(ids)} val cases have fit rows")
    H, P = heavy_reference(ds, heavy, cases)
    h_pres, h_afp = scores(H, P)
    d_h = {x["case"]: x["D_H"] for x in read_jsonl(T.paths(ds)["sim"] / heavy / "cases.jsonl")}
    margin = float(cfg.triage.test.margin)
    n_test = len(load_splits(ds, cfg)["test"])
    curves = {}
    for li, kappa, beta in sorted({k[1:] for k in rows}):
        per = [rows[(c, li, kappa, beta)] for c in cases]
        D = np.array([p["dice"] for p in per])
        pres, afp = scores(D, P)
        x = np.array([p["mean_dice"] - d_h[c] for c, p in zip(cases, per)])
        sd = float(x.std(ddof=1))
        e = {"lam": per[0]["lam"], "lam_i": li, "present_dice": pres, "present_delta": pres - h_pres, "afp": afp,
             "mean_delta": float((D.mean(1) - H.mean(1)).mean()), "passes": float(np.mean([p["passes"] for p in per])),
             "windows": float(np.mean([p["k"] for p in per])), "truncated": float(np.mean([p["truncated"] for p in per])),
             "sd": sd, "n_required": float((1.96 * sd / margin) ** 2)}
        curves.setdefault((kappa, beta), []).append(e)
    def key(c):
        return c["passes"], -c["present_delta"]

    best, best_a = None, None
    for (kappa, beta), cur in curves.items():
        cur.sort(key=lambda e: -e["lam"])
        ok = [e["present_delta"] >= tol and e["afp"] <= h_afp for e in cur]
        i_star = next((i for i in range(len(cur)) if all(ok[i:])), None)
        if i_star is None:
            continue
        cand = {"kappa": kappa, "beta": beta, "powered": cur[i_star]["n_required"] <= n_test, **cur[i_star]}
        if best_a is None or key(cand) < key(best_a):
            best_a = cand
        pw = next((e for e in cur[i_star:] if e["n_required"] <= n_test), None)
        if pw is not None:
            cand = {"kappa": kappa, "beta": beta, "powered": True, **pw}
            if best is None or key(cand) < key(best):
                best = cand
    best = best if best is not None else best_a
    full = [w.get("full_grid_dice") for w in read_jsonl(d / "fit_rows_windows.jsonl") if w.get("full_grid_dice") is not None]
    out = {"ds": ds, "heavy": heavy, "version": "v1.3 (PLAN 4c.13)", "rule": "A+ stable (4c.10); cheapest A+ point with val n_required <= n_test (4c.13a), else cheapest A+ point",
           "tolerance": tol, "n_test": n_test, "a_plus_only": best_a, "cases": len(cases),
           "heavy_present_dice": h_pres, "heavy_afp": h_afp, "absent_pairs": int((~P).sum()), "full_grid_cases": len(full), "selected": best,
           "curves": {f"{k[0]:g}_{k[1]:g}": v for k, v in curves.items()}}
    write_json(d / "select.json", out)
    if best is None:
        log(f"select13 {ds}/{heavy}: no setting meets A+")
    else:
        log(f"select13 {ds}/{heavy}: kappa {best['kappa']:g} beta {best['beta']:g} lambda {best['lam']:.3g} (index {best['lam_i']}): {best['windows']:.1f} windows, "
            f"{best['passes']:.1f} passes, present delta {best['present_delta']:+.4f}, AFP {best['afp']} vs heavy {h_afp}, mean delta {best['mean_delta']:+.4f}, "
            f"val SD {best['sd']:.4f} (n required {best['n_required']:.0f}, test {n_test}, powered {best['powered']})")
    return out


def power13(ds, heavy, margin=0.005, log=print):
    cfg = T.load(ds)
    d = d13(ds, heavy)
    sel = json.loads((d / "select.json").read_text())["selected"]
    if sel is None:
        log(f"power13 {ds}/{heavy}: no selection")
        return None
    ids = set(load_splits(ds, cfg)["val"])
    rows = {r["case"]: r for r in read_jsonl(d / "fit_rows.jsonl")
            if r["lam_i"] == sel["lam_i"] and r["kappa"] == sel["kappa"] and r["beta"] == sel["beta"] and r["case"] in ids}
    d_h = {x["case"]: x["D_H"] for x in read_jsonl(T.paths(ds)["sim"] / heavy / "cases.jsonl")}
    x = np.array([rows[c]["mean_dice"] - d_h[c] for c in sorted(rows)])
    sd = float(x.std(ddof=1))
    n_test = len(load_splits(ds, cfg)["test"])
    out = {"ds": ds, "heavy": heavy, "val_cases": len(x), "val_mean_delta": float(x.mean()), "sd": sd, "n_required": float((1.96 * sd / margin) ** 2),
           "n_test": n_test, "underpowered": bool(n_test < (1.96 * sd / margin) ** 2)}
    write_json(d / "power.json", out)
    log(f"power13 {ds}/{heavy}: val mean delta {x.mean():+.4f}, SD {sd:.4f}, n required {out['n_required']:.0f}, test n {n_test}")
    return out


def lock13(ds, heavy, log=print):
    out = LOCKS / f"v13_{ds}_{heavy}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; the v1.3 lock is written once")
    d = d13(ds, heavy)
    p = d / "select.json"
    sel = json.loads(p.read_text())["selected"]
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "version": "v1.3 (PLAN 4c.13)", "plan_gates_sha256": plan_gates_sha(), "code_sha256": code_sha(),
           "config_sha256": sha(C.CONFIG_DIR / "triage.yaml"), "v13_config_sha256": sha(C.CONFIG_DIR / "triage_v13.yaml"),
           "pairs": {ds: {heavy: {"selected": sel, "select_sha256": sha(p), "fit_rows_sha256": sha(d / "fit_rows.jsonl")}}}}
    write_json(out, rec)
    log(f"lock13 {ds}/{heavy}: written {out}")
    return rec


def check13(ds, heavy):
    p = LOCKS / f"v13_{ds}_{heavy}.json"
    rec = json.loads(p.read_text())
    e = rec["pairs"][ds][heavy]
    d = d13(ds, heavy)
    bad = [n for n, a, b in (("select", sha(d / "select.json"), e["select_sha256"]), ("fit rows", sha(d / "fit_rows.jsonl"), e["fit_rows_sha256"]),
                             ("PLAN.md section 7", plan_gates_sha(), rec["plan_gates_sha256"]),
                             ("triage_v13.yaml", sha(C.CONFIG_DIR / "triage_v13.yaml"), rec["v13_config_sha256"])) if a != b]
    if bad:
        raise RuntimeError(f"v1.3 lock check failed for {ds}/{heavy}: {', '.join(bad)}")
    if e["selected"] is None:
        raise RuntimeError(f"v1.3 has no feasible operating point for {ds}/{heavy}; not run")
    return rec, e["selected"]


def test13(ds, heavy, gpu=None, split="test", log=print):
    rec, sel = check13(ds, heavy)
    d = d13(ds, heavy, "test13" if split == "test" else "replay13")
    tag = tag13(heavy) if split == "test" else f"{tag13(heavy)}_val"
    pred = C.paths(ds)["results"] / tag / "predictions"
    save = {"lam": float(sel["lam"]), "kappa": float(sel["kappa"]), "beta": float(sel["beta"]), "dir": str(pred)}
    cfg, h, ids, spec = spec13(ds, heavy, split, "test13", d / "test_rows.jsonl", save)
    sp = d / "test_spec.json"
    sp.write_text(json.dumps(spec))
    log(f"test13 {ds}/{heavy}: {len(ids)} {split} cases, kappa {sel['kappa']:g} beta {sel['beta']:g} lambda {sel['lam']:.4g}")
    launch(ds, heavy, cfg, h, sp, gpu, log)
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": tag, "lock": rec["created"], "selected": sel}, extra={"tag": tag, "cases": ids})


def report13(ds, heavy, log=print):
    cfg = T.load(ds)
    d = d13(ds, heavy, "test13")
    info = read_jsonl(d / "test_rows_windows.jsonl")
    a, b = case_dice(ds, tag13(heavy)), case_dice(ds, knob_tag(heavy, "tta1_s0.5"))
    if a is None or b is None:
        raise RuntimeError(f"report13 {ds}/{heavy}: evaluate {tag13(heavy)} first")
    c = a.index.intersection(b.index)
    x = (a.loc[c, "dice"] - b.loc[c, "dice"]).to_numpy()
    t = cfg.triage.test
    lo, hi, p = bootstrap(x, int(t.bootstrap), int(t.seed), float(t.margin))
    out = {"ds": ds, "heavy": heavy, "cases": len(c), "dice": float(a.loc[c, "dice"].mean()), "default_dice": float(b.loc[c, "dice"].mean()),
           "delta": float(x.mean()), "ci": [lo, hi], "p_noninferior": p, "H1_unadjusted": bool(p < 0.025),
           "passes": float(np.mean([w["saved_passes"] for w in info])), "default_passes": float(np.mean([w["default_passes"] for w in info])),
           "windows": float(np.mean([w["saved_k"] for w in info]))}
    write_json(d / "report13.json", out)
    log(f"report13 {ds}/{heavy}: v1.3 {out['dice']:.4f} vs heavy {out['default_dice']:.4f}, delta {out['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], p {p:.3f}, "
        f"{out['passes']:.1f} vs {out['default_passes']:.0f} passes")
    return out


if __name__ == "__main__":
    ds, heavy, what = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = sys.argv[4:]
    if what == "fit":
        run13(ds, heavy, n_cases=int(extra[0]) if extra else None)
    elif what == "replay":
        test13(ds, heavy, split="val")
    else:
        {"select": select13, "power": power13, "lock": lock13, "test": test13, "report": report13}[what](ds, heavy)
