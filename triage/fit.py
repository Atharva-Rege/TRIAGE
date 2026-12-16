import json
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from triage.envs import env_python
from scout import config as C
from scout.data.index import load_index
from scout.data.preprocess import load_meta
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from triage import config as T
from triage.gain import class_floors, router_field
from triage.geometry import case_props, geom_for_case, load_plans
from triage.heavy.run import heavy_env, pick_gpu, raw_images
from triage.pipeline import META_KEYS, write_light
from triage.place import Layout

POSITIONS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]


def fit_dir(ds, heavy):
    return T.paths(ds)["fit"] / heavy


def case_gains(args):
    ds, cid, router, floors, tapers, pool, k_max, step, heavy = args
    torch.set_num_threads(4)
    cfg = T.load(ds)
    pre = T.heavy_preprocessed(ds, heavy, cfg)
    plans = load_plans(pre)
    meta = load_meta(cfg, cid)
    geom = geom_for_case(meta, plans, case_props(pre, plans["data_identifier"], cid))
    P = torch.from_numpy(np.load(write_light(ds, [cid]) / f"{cid}.npy").astype(np.float32))
    n_grid = geom.n_windows(step)
    out = {}
    for t in tapers:
        lay = Layout(meta, geom, pool, t)
        _, g = lay.order(lay.field(router_field(router, P, ds, np.ones(len(floors)), floors)), min(n_grid, 2 * k_max))
        out[str(t)] = [float(v) for v in g[:k_max]]
    return cid, out


def lambda_grid(gains, k_max):
    out = {}
    for t in next(iter(gains.values())):
        per = [g[t] for g in gains.values()]
        lams = [1e30]
        for pos in POSITIONS:
            if pos > k_max:
                break
            have = [g[pos - 1] for g in per if len(g) >= pos]
            if len(have) * 2 >= len(per):
                lams.append(float(np.median(have)))
        lams.append(-1.0)
        out[t] = sorted(set(lams), reverse=True)
    return out


def run_fit(ds, heavy, n_cases=None, gpu=None, select_only=False, log=print):
    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    f = cfg.triage.fit
    split = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    ids = split["val"][: n_cases or None]
    d = fit_dir(ds, heavy)
    d.mkdir(parents=True, exist_ok=True)
    out = d / "fit_rows.jsonl"
    if not select_only:
        router = str(cfg.triage.run.router)
        floors = class_floors([load_meta(cfg, c) for c in split["train"]], ds, float(cfg.triage.sim.floor_percentile))
        tapers = [float(t) for t in f.tapers]
        k_max = int(f.k_max)
        ld = write_light(ds, ids)
        jobs = [(ds, c, router, floors, tapers, int(cfg.triage.sim.pool), k_max, float(cfg.triage.step), heavy) for c in ids]
        with ProcessPoolExecutor(int(cfg.triage.sim.workers) // 2) as ex:
            gains = dict(ex.map(case_gains, jobs))
        lams = lambda_grid(gains, k_max)
        log(f"fit {ds}/{heavy}: lambda grid sizes " + ", ".join(f"tau {t}: {len(v)}" for t, v in lams.items()))
        spec = {"mode": "fit", "ds": ds, "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
                "out": str(out), "router": router, "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step), "k_max": k_max, "tapers": tapers,
                "lambdas": lams, "kappas": [float(k) for k in f.kappas], "betas": [float(b) for b in f.betas], "check_cpu_export": True,
                "n_classes": 4 if ds == "brats" else len(idx["classes"]), "floors": floors.tolist(),
                "cases": [{"case": c, "images": raw_images(ds, heavy, c, "val", cfg), "gt": str(idx["cases"][c]["label"]), "light": str(ld / f"{c}.npy"),
                           "meta": {k: load_meta(cfg, c)[k] for k in META_KEYS}, "phi": [1.0] * len(floors)} for c in ids]}
        sp = d / "fit_spec.json"
        sp.write_text(json.dumps(spec))
        g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
        log(f"fit {ds}/{heavy}: {len(ids)} val cases on GPU {g}, router {router}")
        rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
        if rc != 0:
            raise RuntimeError(f"heavy worker failed with code {rc}")
    return select(ds, heavy, ids, out, cfg, log)


def bootstrap_lo(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.percentile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), 2.5))


def select(ds, heavy, ids, out, cfg, log=print):
    rows = {}
    for r in read_jsonl(out):
        rows[(r["case"], r["taper"], r["lam_i"], r["kappa"], r["beta"])] = r
    sim = {x["case"]: x for x in read_jsonl(T.paths(ds)["sim"] / heavy / "cases.jsonl")}
    cases = sorted({k[0] for k in rows} & set(ids))
    d_h = np.array([sim[c]["D_H"] for c in cases])
    default_passes = np.array([sim[c]["N"] * int(cfg.triage.mirror_passes) for c in cases], dtype=np.float64)
    tol = float(cfg.triage.fit.tolerance)
    configs = sorted({k[1:] for k in rows})
    curves = {}
    for taper, li, kappa, beta in configs:
        per = [rows.get((c, taper, li, kappa, beta)) for c in cases]
        if any(p is None for p in per):
            continue
        dice = np.array([p["mean_dice"] for p in per])
        e = {"lam": per[0]["lam"], "lam_i": li, "dice": float(dice.mean()), "delta": float((dice - d_h).mean()), "delta_lo": bootstrap_lo(dice - d_h),
             "passes": float(np.mean([p["passes"] for p in per])), "windows": float(np.mean([p["k"] for p in per])),
             "truncated": float(np.mean([p["truncated"] for p in per])), "per_case_k": [p["k"] for p in per],
             "sim_dice": float(np.mean([sim[c]["curves"]["risk"]["dice"][min(p["k"], len(sim[c]["curves"]["risk"]["dice"]) - 1)] for c, p in zip(cases, per)]))}
        curves.setdefault(f"{taper}|{kappa}|{beta}", []).append(e)
    picks = {"first": None, "stable": None}
    for key, cur in curves.items():
        cur.sort(key=lambda e: -e["lam"])
        ok = [e["delta"] >= tol for e in cur]
        stars = {"first": next((e for e in cur if e["delta"] >= tol), None),
                 "stable": next((e for i, e in enumerate(cur) if all(ok[i:])), None)}
        for rule, star in stars.items():
            if star is None:
                continue
            cand = {"taper": float(key.split("|")[0]), "kappa": float(key.split("|")[1]), "beta": float(key.split("|")[2]), **star}
            b = picks[rule]
            if b is None or (cand["passes"], -cand["delta"]) < (b["passes"], -b["delta"]):
                picks[rule] = cand
    best = picks[str(cfg.triage.fit.rule)]
    summ = {"ds": ds, "heavy": heavy, "router": str(cfg.triage.run.router), "cases": len(cases), "D_H": float(d_h.mean()),
            "default_passes": float(default_passes.mean()), "tolerance": tol, "rule": str(cfg.triage.fit.rule), "selected": best, "picks": picks}
    if best is not None:
        g = cfg.triage.gates
        summ["reduction"] = float(default_passes.mean() / max(best["passes"], 1e-9))
        summ["G2"] = {"sim_gap": best["dice"] - best["sim_dice"], "delta": best["delta"], "delta_lo": best["delta_lo"],
                      "pass": best["dice"] - best["sim_dice"] >= -0.003 and best["delta"] >= tol and best["delta_lo"] >= -0.005}
        summ["H2_on_val"] = {"reduction": summ["reduction"], "pass": summ["reduction"] >= float(g.h2_min_reduction)}
    write_json(fit_dir(ds, heavy) / "fit.json", summ)
    write_json(fit_dir(ds, heavy) / "fit_curves.json", curves)
    if best is None:
        log(f"fit {ds}/{heavy}: no setting reaches heavy default {tol:+.3f} on val")
        return summ
    log(f"fit {ds}/{heavy}: {len(cases)} cases, heavy default {d_h.mean():.4f} at {default_passes.mean():.0f} passes")
    log(f"   selected tau {best['taper']} kappa {best['kappa']:g} beta {best['beta']:g} lambda* {best['lam']:.3g}: Dice {best['dice']:.4f} "
        f"(delta {best['delta']:+.4f}, 95% lo {best['delta_lo']:+.4f}), {best['windows']:.1f} windows, {best['passes']:.1f} passes "
        f"({summ['reduction']:.1f}x fewer), sim {best['sim_dice']:.4f}, truncated {best['truncated']:.2f}")
    log(f"   G2 {'PASS' if summ['G2']['pass'] else 'FAIL'} {summ['G2']}  H2(val) {'PASS' if summ['H2_on_val']['pass'] else 'FAIL'}")
    for rule, b in picks.items():
        if b is not None:
            log(f"   rule {rule:6s}: tau {b['taper']} kappa {b['kappa']:g} beta {b['beta']:g} lambda {b['lam']:.3g}, {b['passes']:.1f} passes "
                f"({default_passes.mean() / max(b['passes'], 1e-9):.1f}x fewer), delta {b['delta']:+.4f} (95% lo {b['delta_lo']:+.4f})")
    return summ
