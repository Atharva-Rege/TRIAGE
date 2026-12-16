import json
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from triage.envs import env_python
from scout import config as C
from scout.data.index import load_index
from scout.data.preprocess import load_meta
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from triage import config as T
from triage.gain import class_floors, phi_from_counts
from triage.heavy.run import heavy_env, pick_gpu, raw_images
from triage.sim import counts_job, scout_probs, scout_temperature

META_KEYS = ("native_shape", "perm", "affine", "scout_grid")


def light_dir(ds):
    return C.work_root() / "data" / "triage" / ds / "light"


def write_light(ds, ids):
    d = light_dir(ds)
    d.mkdir(parents=True, exist_ok=True)
    temp = scout_temperature(ds)
    for cid in ids:
        f = d / f"{cid}.npy"
        if not f.exists():
            np.save(f, scout_probs(ds, cid, temp).numpy().astype(np.float16))
    return d


def val_phi(ds, heavy, cfg, log=print):
    ids = load_splits(ds, cfg)["val"]
    cache = T.paths(ds)["root"] / "run" / heavy / "fix_counts.json"
    if cache.exists():
        counts = {c: np.asarray(v) for c, v in json.loads(cache.read_text()).items()}
    else:
        with ProcessPoolExecutor(int(cfg.triage.sim.workers)) as ex:
            counts = dict(ex.map(counts_job, [(ds, heavy, c, int(cfg.triage.sim.threads)) for c in ids]))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({c: v.tolist() for c, v in counts.items()}))
        log(f"run {ds}/{heavy}: fixability counts for {len(ids)} val cases cached")
    total = sum(counts.values())
    return {c: phi_from_counts(total - counts[c]).tolist() for c in ids}


def run_val(ds, heavy, n_cases=None, gpu=None, tag="e2e", log=print):
    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    r = cfg.triage.run
    split = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    ids = split["val"][: n_cases or None]
    phis = val_phi(ds, heavy, cfg, log)
    floors = class_floors([load_meta(cfg, c) for c in split["train"]], ds, float(cfg.triage.sim.floor_percentile))
    ld = write_light(ds, ids)
    out = T.paths(ds)["root"] / "run" / heavy / f"val_{tag}.jsonl"
    spec = {"mode": "run", "ds": ds, "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(out), "router": str(r.router), "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step),
            "k_points": [int(k) for k in r.k_points], "k_max": max(int(k) for k in r.k_points), "mirror_modes": list(r.mirror_modes),
            "tapers": [float(t) for t in r.tapers], "betas": [float(b) for b in r.betas], "check_cpu_export": bool(r.check_cpu_export),
            "n_classes": 4 if ds == "brats" else len(idx["classes"]), "floors": floors.tolist(),
            "cases": [{"case": c, "images": raw_images(ds, heavy, c, "val", cfg), "gt": str(idx["cases"][c]["label"]), "light": str(ld / f"{c}.npy"),
                       "meta": {k: load_meta(cfg, c)[k] for k in META_KEYS}, "phi": phis[c]} for c in ids]}
    sp = out.parent / f"val_{tag}_spec.json"
    sp.write_text(json.dumps(spec))
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    log(f"run {ds}/{heavy}: {len(ids)} val cases on GPU {g}, router {r.router}")
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    return summarize_val(ds, heavy, ids, out, str(r.router), log)


def summarize_val(ds, heavy, ids, out, router, log=print):
    rows = [x for x in read_jsonl(out) if x["case"] in set(ids)]
    sim = {}
    sp = T.paths(ds)["sim"] / heavy / "cases.jsonl"
    if sp.exists():
        sim = {x["case"]: x for x in read_jsonl(sp)}
    cases = sorted({x["case"] for x in rows})
    d_h = {c: sim[c]["D_H"] for c in cases if c in sim}
    groups = {}
    k0 = {x["case"]: x for x in rows if x["k"] == 0}
    for mode in sorted({x["mirror"] for x in rows}):
        for taper in sorted({x["taper"] for x in rows}):
            for beta in sorted({x["beta"] for x in rows}):
                groups[(mode, taper, beta, 0)] = k0
    for x in rows:
        if x["k"] > 0:
            groups.setdefault((x["mirror"], x["taper"], x["beta"], x["k"]), {})[x["case"]] = x
    table = []
    for (mode, taper, beta, k), per in sorted(groups.items()):
        if len(per) != len(cases):
            continue
        d = np.array([per[c]["mean_dice"] for c in cases])
        e = {"mirror": mode, "taper": taper, "beta": beta, "k": k, "dice": float(d.mean()), "passes": float(np.mean([per[c]["passes"] for c in cases]))}
        if len(d_h) == len(cases):
            e["delta_vs_heavy"] = float(np.mean([per[c]["mean_dice"] - d_h[c] for c in cases]))
        if all(c in sim and router in sim[c]["curves"] for c in cases):
            e["sim_dice"] = float(np.mean([sim[c]["curves"][router]["dice"][min(k, len(sim[c]["curves"][router]["dice"]) - 1)] for c in cases]))
        table.append(e)
    checks = [x["gpu_vs_cpu_export"] for x in rows if "gpu_vs_cpu_export" in x]
    summ = {"ds": ds, "heavy": heavy, "router": router, "cases": cases, "D_H": float(np.mean(list(d_h.values()))) if d_h else None,
            "D_L_sim": float(np.mean([sim[c]["D_L"] for c in cases])) if all(c in sim for c in cases) else None,
            "gpu_vs_cpu_export_min": min(checks, default=None),
            "select_s_median": float(np.median([x["select_s"] for x in rows])), "table": table}
    write_json(out.with_name(out.stem + "_summary.json"), summ)
    log(f"run {ds}/{heavy}: {len(cases)} cases, heavy default {summ['D_H']}, light (sim) {summ['D_L_sim']}, GPU vs CPU export min {summ['gpu_vs_cpu_export_min']}")
    show = 0.5 if any(e["taper"] == 0.5 for e in table) else table[0]["taper"]
    for e in table:
        if e["taper"] == show and e["beta"] in (0.0, max(x["beta"] for x in table)):
            log(f"   {e['mirror']:4s} beta {e['beta']:<5g} K {e['k']:3d} passes {e['passes']:6.1f} Dice {e['dice']:.4f}"
                + (f"  vs heavy {e['delta_vs_heavy']:+.4f}" if "delta_vs_heavy" in e else "") + (f"  sim {e['sim_dice']:.4f}" if "sim_dice" in e else ""))
    return summ
