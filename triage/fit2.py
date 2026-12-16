import json
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from triage.envs import env_python
from scout import config as C
from scout.data.preprocess import load_meta, load_pre
from scout.io import read_json, read_jsonl, write_json
from triage import config as T
from triage.fit import bootstrap_lo, fit_dir, lambda_grid
from triage.gain import class_floors
from triage.geometry import case_props, geom_for_case, load_plans
from triage.heavy.run import heavy_env, pick_gpu
from triage.lock import lock_entry
from triage.miss import count_case, finish_table, miss_risk, scout_spacing, zdist_mm
from triage.oof import oof_paths
from triage.place import Layout

KINDS = {"miss": (True, True), "miss_nopres": (True, False), "pres": (False, True)}


def v2cfg():
    return C.to_cfg(C.read_yaml("triage_v2.yaml"))


def v2_dir(ds, heavy):
    return T.paths(ds)["root"] / "fit_v2" / heavy


def miss_dir(ds):
    return T.paths(ds)["root"] / "miss"


def field_dir(ds, tag, kind):
    return C.work_root() / "data" / "triage" / ds / "fields" / tag / kind


def train_floors(ds):
    cfg = T.load(ds)
    from scout.data.splits import load_splits

    return class_floors([load_meta(cfg, c) for c in load_splits(ds, cfg)["train"]], ds, float(cfg.triage.sim.floor_percentile))


def truth_scout(ds, cfg, cid):
    lab = np.asarray(load_pre(cfg, cid)[1])
    return torch.from_numpy(lab > 127) if ds == "brats" else torch.from_numpy(lab.argmax(0))


def count_job(args):
    ds, cid, threads = args
    torch.set_num_threads(threads)
    cfg = C.load(ds)
    meta = load_meta(cfg, cid)
    P = torch.from_numpy(np.load(oof_paths(ds)["probs"] / f"{cid}_P.npy").astype(np.float32))
    n, h = count_case(P, truth_scout(ds, cfg, cid), scout_spacing(meta), zdist_mm(meta), ds == "brats")
    return cid, n.numpy(), h.numpy()


def crossfit_folds(ids, k, seed):
    rng = np.random.default_rng(int(seed))
    perm = [ids[i] for i in rng.permutation(len(ids))]
    return [sorted(perm[i::k]) for i in range(k)]


def run_tables(ds, log=print):
    v = v2cfg()
    folds = read_json(oof_paths(ds)["splits"])["folds"]
    ids = sorted(sum(folds, []))
    d = miss_dir(ds)
    d.mkdir(parents=True, exist_ok=True)
    cp = d / "counts.npz"
    if cp.exists() and sorted(np.load(cp)["ids"].tolist()) == ids:
        z = np.load(cp)
        cid, n, h = z["ids"].tolist(), z["n"], z["h"]
    else:
        threads = max(1, 96 // int(v.miss.workers))
        with ProcessPoolExecutor(int(v.miss.workers)) as ex:
            res = list(ex.map(count_job, [(ds, c, threads) for c in ids]))
        cid = [r[0] for r in res]
        n = np.stack([r[1] for r in res])
        h = np.stack([r[2] for r in res])
        np.savez_compressed(cp, ids=np.array(cid), n=n, h=h)
    pos = {c: i for i, c in enumerate(cid)}
    tab = finish_table(torch.from_numpy(n.sum(0)), torch.from_numpy(h.sum(0)))
    torch.save(tab, d / "table.pt")
    cf = crossfit_folds(ids, int(v.miss.crossfit_folds), int(v.miss.seed))
    for f, held in enumerate(cf):
        keep = np.array([pos[c] for c in ids if c not in set(held)])
        torch.save(finish_table(torch.from_numpy(n[keep].sum(0)), torch.from_numpy(h[keep].sum(0))), d / f"table_cf{f}.pt")
    write_json(d / "crossfit.json", {"folds": cf, "seed": int(v.miss.seed)})
    nn, hh = n.sum(0), h.sum(0)
    rate = hh.sum(axis=(1, 3, 4)) / np.maximum(nn.sum(axis=(1, 3, 4)), 1)
    log(f"miss {ds}: table from {len(ids)} out-of-fold scans ({len(cf)} cross-fit folds); observed miss rate by confidence bin "
        f"(all channels): {np.round(rate.sum(0) / max(rate.shape[0], 1), 4).tolist()}")
    return tab


def field_job(args):
    ds, cid, light, table, floors, kinds, tag, threads = args
    torch.set_num_threads(threads)
    meta = load_meta(T.load(ds), cid)
    P = torch.from_numpy(np.load(light).astype(np.float32))
    tab = torch.load(table, weights_only=True) if table else None
    out = {}
    for kind in kinds:
        use_t, pres = KINDS[kind]
        f = miss_risk(P, tab if use_t else None, scout_spacing(meta), zdist_mm(meta), floors, ds == "brats", pres)
        p = field_dir(ds, tag, kind) / f"{cid}.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, f.numpy().astype(np.float32))
        out[kind] = str(p)
    return cid, out


def write_fields(ds, cases, kinds, tag, table=None, log=print):
    table = table or str(miss_dir(ds) / "table.pt")
    floors = train_floors(ds)
    v = v2cfg()
    jobs = [(ds, c["case"], c["light"], table, floors, kinds, tag, max(1, 96 // int(v.miss.workers))) for c in cases]
    with ProcessPoolExecutor(int(v.miss.workers)) as ex:
        res = dict(ex.map(field_job, jobs))
    log(f"fields {ds}/{tag}: {', '.join(kinds)} for {len(res)} cases")
    return res


def gains_job(args):
    ds, cid, meta, field, tapers, pool, k_max, step = args
    torch.set_num_threads(4)
    pre = T.nnunet_preprocessed(ds)
    plans = load_plans(pre)
    geom = geom_for_case(meta, plans, case_props(pre, plans["data_identifier"], cid))
    f = torch.from_numpy(np.load(field).astype(np.float32))
    n_grid = geom.n_windows(step)
    out = {}
    for t in tapers:
        lay = Layout(meta, geom, pool, t)
        _, g = lay.order(lay.field(f), min(n_grid, 2 * k_max))
        out[str(t)] = [float(v) for v in g[:k_max]]
    return cid, out


def v1_spec(ds, heavy):
    return json.loads((fit_dir(ds, heavy) / "fit_spec.json").read_text())


def build_lambdas(ds, base, fields, kinds, log=print):
    cfg = T.load(ds)
    v = v2cfg()
    tapers = [float(t) for t in v.fit.tapers]
    k_max = int(v.loop.k_max)
    out = {"r": base["lambdas"]}
    for kind in kinds:
        jobs = [(ds, c["case"], c["meta"], fields[c["case"]][kind], tapers, int(cfg.triage.sim.pool), k_max, float(cfg.triage.step)) for c in base["cases"]]
        with ProcessPoolExecutor(int(v.miss.workers)) as ex:
            gains = dict(ex.map(gains_job, jobs))
        out[kind] = lambda_grid(gains, k_max)
        log(f"lambda grid {ds}/{kind}: " + ", ".join(f"tau {t}: {[f'{x:.3g}' for x in g]}" for t, g in out[kind].items()))
    return out


def variant_list(names, extra=None):
    v = v2cfg()
    out = []
    for n in names:
        d = {"name": n, **(dict(v.variants[n]) if n in v.variants else {})}
        d.update((extra or {}).get(n, {}))
        out.append(d)
    return out


def run_fit2(ds, heavy, names, tag, n_cases=None, gpu=None, extra=None, save=None, cases=None, field_tag="val", log=print):
    cfg = T.load(ds)
    v = v2cfg()
    h = cfg.triage.heavies[heavy]
    base = v1_spec(ds, heavy)
    if cases is not None:
        base = {**base, "cases": cases}
    base["cases"] = base["cases"][: n_cases or None]
    variants = variant_list(names, extra)
    kinds = sorted({x["risk"] for x in variants} - {"r"})
    fields = {}
    if kinds:
        fields = write_fields(ds, base["cases"], kinds, field_tag, log=log)
    lp = v2_dir(ds, heavy) / "lambdas_val.json"
    lams = json.loads(lp.read_text()) if lp.exists() else {}
    if any(k not in lams for k in ["r", *kinds]):
        if field_tag != "val":
            raise RuntimeError(f"lambda grid for {kinds} must come from the val fit ({lp})")
        lams = {**lams, **build_lambdas(ds, base, fields, [k for k in kinds if k not in lams], log)}
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(lams))
    d = v2_dir(ds, heavy)
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{tag}_rows.jsonl"
    spec = {"mode": "fit2", "ds": ds, "model_dir": base["model_dir"], "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(out), "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step), "k_max": int(v.loop.k_max),
            "tapers": sorted({float(t) for x in variants for t in (x.get("tapers") or v.fit.tapers)}), "lambdas": lams,
            "kappas": [float(k) for k in v.fit.kappas], "betas": [float(b) for b in v.fit.betas], "variants": variants, "n_classes": base["n_classes"],
            "floors": base["floors"], "save": save or [],
            "cases": [{**c, "fields": fields.get(c["case"], {})} for c in base["cases"]]}
    sp = d / f"{tag}_spec.json"
    sp.write_text(json.dumps(spec))
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    log(f"fit2 {ds}/{heavy}/{tag}: {len(spec['cases'])} cases on GPU {g}, variants {names}")
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    return out


def heavy_default(ds, heavy):
    return {x["case"]: x["D_H"] for x in read_jsonl(T.paths(ds)["sim"] / heavy / "cases.jsonl")}


def curves(rows, d_h, cases):
    per = {}
    for r in rows:
        per.setdefault((r["variant"], r["taper"], r["kappa"], r["beta"], r["lam_i"]), {})[r["case"]] = r
    out = {}
    for (var, taper, kappa, beta, li), m in per.items():
        if not all(c in m for c in cases):
            continue
        x = [m[c] for c in cases]
        dice = np.array([r["mean_dice"] for r in x])
        dh = np.array([d_h[c] for c in cases])
        out.setdefault(var, {}).setdefault((taper, kappa, beta), []).append(
            {"lam_i": li, "lam": x[0]["lam"], "dice": float(dice.mean()), "delta": float((dice - dh).mean()), "delta_lo": bootstrap_lo(dice - dh),
             "passes": float(np.mean([r["passes"] for r in x])), "windows": float(np.mean([r["k"] for r in x])),
             "followups": float(np.mean([r["followups"] for r in x])), "k0": float(np.mean([r["k0"] for r in x])),
             "tail": int(np.sum(dice - dh < -0.01)), "tail_loss": float(np.mean(np.maximum(0.0, dh - dice - 0.01))), "per_case": [float(v) for v in dice]})
    return out


def select_rule(cur, tol, rule="stable"):
    best = None
    for (taper, kappa, beta), c in cur.items():
        c = sorted(c, key=lambda e: -e["lam"])
        ok = [e["delta"] >= tol for e in c]
        star = next((e for i, e in enumerate(c) if all(ok[i:])), None) if rule == "stable" else next((e for e in c if e["delta"] >= tol), None)
        if star is None:
            continue
        cand = {"taper": taper, "kappa": kappa, "beta": beta, **{k: v for k, v in star.items() if k != "per_case"}, "per_case": star["per_case"]}
        if best is None or (cand["passes"], -cand["delta"]) < (best["passes"], -best["delta"]):
            best = cand
    return best


def select2(ds, heavy, tag, log=print, parts=None):
    v = v2cfg()
    rows = []
    for t in parts or [tag]:
        p = v2_dir(ds, heavy) / f"{t}_rows.jsonl"
        if p.exists():
            rows += read_jsonl(p)
    d_h = heavy_default(ds, heavy)
    cases = sorted({r["case"] for r in rows})
    cur = curves(rows, d_h, cases)
    out = {"ds": ds, "heavy": heavy, "tag": tag, "grid": str(v.fit.get("grid", "full")), "cases": len(cases), "D_H": float(np.mean([d_h[c] for c in cases])),
           "variants": {}}
    lock = lock_entry(ds, heavy)["selected"]
    key = (float(lock["taper"]), float(lock["kappa"]), float(lock["beta"]))
    if str(v.fit.get("grid", "full")) == "lock":
        cur = {var: {key: c[key]} for var, c in cur.items() if key in c}
    for var, c in cur.items():
        sel = select_rule(c, float(v.fit.tolerance), str(v.fit.rule))
        out["variants"][var] = {"selected": sel, "curves": {f"{k[0]}|{k[1]:g}|{k[2]:g}": sorted(e, key=lambda e: -e["lam"]) for k, e in c.items()}}
        if sel:
            log(f"select2 {ds}/{heavy}/{tag} {var:12s}: tau {sel['taper']} kappa {sel['kappa']:g} beta {sel['beta']:g} lam {sel['lam']:.3g}: Dice {sel['dice']:.4f} "
                f"delta {sel['delta']:+.4f} (lo {sel['delta_lo']:+.4f}) passes {sel['passes']:.1f} windows {sel['windows']:.1f} (follow-ups {sel['followups']:.2f}) "
                f"tail {sel['tail']} tail loss {sel['tail_loss'] * 100:.3f} pts")
        else:
            log(f"select2 {ds}/{heavy}/{tag} {var:12s}: no setting reaches the tolerance")
        if key in c:
            e = next((e for e in c[key] if e["lam_i"] == int(lock["lam_i"])), None)
            if e:
                out["variants"][var]["at_v1_lock"] = {k: v for k, v in e.items()}
    write_json(v2_dir(ds, heavy) / f"{tag}_select.json", out)
    return out
