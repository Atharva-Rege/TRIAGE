import json
import subprocess

import numpy as np
import pandas as pd

from triage.envs import env_python
from scout import config as C
from scout.data.index import load_index
from scout.data.preprocess import load_meta
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from scout.timing import write_done
from triage import config as T
from triage.gain import class_floors
from triage.heavy.run import heavy_env, pick_gpu, raw_images
from triage.knobs import knob_tag
from triage.lock import check_lock
from triage.pipeline import META_KEYS, write_light


def test_dir(ds, heavy):
    return T.paths(ds)["root"] / "test" / heavy


def triage_tag(heavy, cfg):
    t = cfg.triage.test
    return f"triage_{heavy}_{t.router}_{t.point}"


def uniq(xs):
    out = []
    for x in xs:
        if float(x) not in out:
            out.append(float(x))
    return out


def run_test(ds, heavy, n_cases=None, gpu=None, log=print):
    cfg = T.load(ds)
    t = cfg.triage.test
    if str(t.router) != str(cfg.triage.run.router):
        raise ValueError(f"test router {t.router} differs from the fitted router {cfg.triage.run.router}")
    rec, e = check_lock(ds, heavy, log)
    sel = e["selected"]
    h = cfg.triage.heavies[heavy]
    split = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    ids = split["test"][: n_cases or None]
    d = test_dir(ds, heavy)
    d.mkdir(parents=True, exist_ok=True)
    tag = triage_tag(heavy, cfg)
    pred = C.paths(ds)["results"] / tag / "predictions"
    floors = class_floors([load_meta(cfg, c) for c in split["train"]], ds, float(cfg.triage.sim.floor_percentile))
    ld = write_light(ds, ids)
    taper = float(sel["taper"])
    spec = {"mode": "test", "ds": ds, "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(d / "test_rows.jsonl"), "router": str(t.router), "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step),
            "k_max": int(cfg.triage.fit.k_max), "tapers": [taper], "lambdas": {str(taper): e["lambdas"]},
            "kappas": uniq([sel["kappa"], *t.ablation_kappas]), "betas": uniq([sel["beta"], *t.ablation_betas]), "check_cpu_export": False,
            "n_classes": 4 if ds == "brats" else len(idx["classes"]), "floors": floors.tolist(),
            "save": {"taper": taper, "lam_i": int(sel["lam_i"]), "kappa": float(sel["kappa"]), "beta": float(sel["beta"]), "dir": str(pred)},
            "cases": [{"case": c, "images": raw_images(ds, heavy, c, "test", cfg), "gt": str(idx["cases"][c]["label"]), "light": str(ld / f"{c}.npy"),
                       "meta": {k: load_meta(cfg, c)[k] for k in META_KEYS}, "phi": [1.0] * len(floors)} for c in ids]}
    sp = d / "test_spec.json"
    sp.write_text(json.dumps(spec))
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    log(f"test {ds}/{heavy}: {len(ids)} test cases on GPU {g}, locked tau {taper} kappa {sel['kappa']:g} beta {sel['beta']:g} lambda* {sel['lam']:.4g}")
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    if all((pred / f"{c}.nii.gz").exists() for c in split["test"]):
        write_done(pred.parent, {"tag": tag, "lock": rec["created"], "selected": sel}, extra={"tag": tag, "cases": split["test"]})
        log(f"test {ds}/{heavy}: all {len(split['test'])} predictions written to {pred}")
    return summarize_test(ds, heavy, log)


def roi_job(args):
    import torch

    from triage.sim import light_native, roi_box, scout_probs, scout_temperature

    ds, cid, margin = args
    torch.set_num_threads(4)
    cfg = T.load(ds)
    meta = load_meta(cfg, cid)
    box = roi_box(light_native(scout_probs(ds, cid, scout_temperature(ds)), meta, ds), meta, margin)
    return cid, box


def run_match(ds, heavy, router, n_cases=None, gpu=None, log=print):
    from concurrent.futures import ProcessPoolExecutor

    cfg = T.load(ds)
    rec, e = check_lock(ds, heavy, log)
    sel = e["selected"]
    h = cfg.triage.heavies[heavy]
    split = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    ids = split["test"][: n_cases or None]
    wins = {w["case"]: w for w in read_jsonl(test_dir(ds, heavy) / "test_rows_windows.jsonl")}
    if router != "roi_full" and not all(c in wins for c in ids):
        raise RuntimeError(f"match {ds}/{heavy}/{router}: the risk test run is incomplete ({len(wins)}/{len(ids)} cases)")
    d = test_dir(ds, heavy)
    tag = f"triage_{heavy}_{router}"
    pred = C.paths(ds)["results"] / tag / "predictions"
    floors = class_floors([load_meta(cfg, c) for c in split["train"]], ds, float(cfg.triage.sim.floor_percentile))
    ld = write_light(ds, ids)
    boxes = {}
    if router.startswith("roi"):
        with ProcessPoolExecutor(int(cfg.triage.sim.workers)) as ex:
            boxes = dict(ex.map(roi_job, [(ds, c, float(cfg.triage.sim.roi_margin_mm)) for c in ids]))
    beta = 0.0 if router == "roi_full" else float(sel["beta"])
    spec = {"mode": "match", "ds": ds, "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(d / f"match_{router}.jsonl"), "router": router, "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step),
            "taper": float(sel["taper"]), "beta": beta, "n_classes": 4 if ds == "brats" else len(idx["classes"]), "floors": floors.tolist(),
            "save_dir": str(pred),
            "cases": [{"case": c, "images": raw_images(ds, heavy, c, "test", cfg), "gt": str(idx["cases"][c]["label"]), "light": str(ld / f"{c}.npy"),
                       "meta": {k: load_meta(cfg, c)[k] for k in META_KEYS}, "roi": boxes.get(c),
                       "match": {"k": wins[c]["saved_k"], "m": wins[c]["saved_mirrored"]} if c in wins else None} for c in ids]}
    sp = d / f"match_{router}_spec.json"
    sp.write_text(json.dumps(spec))
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    log(f"match {ds}/{heavy}/{router}: {len(ids)} test cases on GPU {g}" + ("" if router == "roi_full" else ", windows and mirrors matched to the locked risk run"))
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    rows = read_jsonl(d / f"match_{router}_windows.jsonl")
    if all((pred / f"{c}.nii.gz").exists() for c in split["test"]):
        write_done(pred.parent, {"tag": tag, "lock": rec["created"], "router": router}, extra={"tag": tag, "cases": split["test"]})
    log(f"match {ds}/{heavy}/{router}: {len(rows)} cases, Dice (in worker) {np.mean([r['saved_dice'] for r in rows]):.4f}, "
        f"{np.mean([r['passes'] for r in rows]):.1f} passes per volume")
    return rows


def run_grid_counts(ds, heavy, gpu=None, log=print):
    from triage.knobs import SETTINGS

    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    ids = load_splits(ds, cfg)["test"]
    d = test_dir(ds, heavy)
    d.mkdir(parents=True, exist_ok=True)
    spec = {"mode": "grid", "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "out": str(d / "grid.jsonl"),
            "steps": sorted({float(v[1]) for v in SETTINGS.values()}), "cases": [{"case": c, "images": raw_images(ds, heavy, c, "test", cfg)} for c in ids]}
    sp = d / "grid_spec.json"
    sp.write_text(json.dumps(spec))
    g = pick_gpu(4.0, gpu, log=log)
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"grid worker failed with code {rc}")
    rows = read_jsonl(d / "grid.jsonl")
    log(f"grid {ds}/{heavy}: {len(rows)} test cases, mean windows " + ", ".join(f"step {k}: {np.mean([r['windows'][k] for r in rows]):.1f}" for k in rows[0]["windows"]))


def knob_passes(ds, heavy, setting):
    from triage.knobs import SETTINGS

    p = test_dir(ds, heavy) / "grid.jsonl"
    if not p.exists():
        return None
    tta, step = SETTINGS[setting]
    rows = read_jsonl(p)
    return float(np.mean([r["windows"][str(float(step))] * (r["mirror_passes"] if tta else 1) for r in rows]))


def summarize_test(ds, heavy, log=print):
    cfg = T.load(ds)
    d = test_dir(ds, heavy)
    spec = json.loads((d / "test_spec.json").read_text())
    sv = spec["save"]
    wins = {w["case"]: w for w in read_jsonl(d / "test_rows_windows.jsonl")}
    rows = read_jsonl(d / "test_rows.jsonl")
    cases = sorted(wins)
    per = {}
    for r in rows:
        per.setdefault((r["lam_i"], r["kappa"], r["beta"]), {})[r["case"]] = r
    curves = {}
    for (li, kappa, beta), m in sorted(per.items()):
        if len(m) != len(cases):
            continue
        curves.setdefault(f"{kappa:g}|{beta:g}", []).append({"lam_i": li, "lam": m[cases[0]]["lam"], "dice": float(np.mean([m[c]["mean_dice"] for c in cases])),
                                                             "passes": float(np.mean([m[c]["passes"] for c in cases])),
                                                             "windows": float(np.mean([m[c]["k"] for c in cases])),
                                                             "truncated": float(np.mean([m[c]["truncated"] for c in cases]))})
    w = [wins[c] for c in cases]
    passes = float(np.mean([x["saved_passes"] for x in w]))
    default = float(np.mean([x["default_passes"] for x in w]))
    summ = {"ds": ds, "heavy": heavy, "cases": len(cases), "selected": sv, "passes": passes, "windows": float(np.mean([x["saved_k"] for x in w])),
            "default_passes": default, "no_mirror_passes": float(np.mean([x["no_mirror_passes"] for x in w])),
            "reduction": default / max(passes, 1e-9), "truncated": float(np.mean([x["saved_truncated"] for x in w])),
            "dice_in_worker": float(np.mean([x["saved_dice"] for x in w])), "light_dice": float(np.mean([x["k0_dice"] for x in w])),
            "median_s": {k: float(np.median([x[k] for x in w])) for k in ("preprocess_s", "select_s", "network_all_s", "export_gpu_s", "write_s")},
            "curves": curves}
    summ["H2"] = {"reduction": summ["reduction"], "pass": summ["reduction"] >= float(cfg.triage.gates.h2_min_reduction)}
    write_json(d / "test_summary.json", summ)
    log(f"test {ds}/{heavy}: {len(cases)} cases, light {summ['light_dice']:.4f}, TRIAGE (in worker) {summ['dice_in_worker']:.4f} with {summ['windows']:.1f} windows, "
        f"{passes:.1f} passes vs {default:.0f} default ({summ['reduction']:.1f}x, H2 {'PASS' if summ['H2']['pass'] else 'FAIL'}), truncated {summ['truncated']:.2f}")
    return summ


def case_dice(ds, tag):
    p = C.paths(ds)["results"] / tag / "metrics.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df.groupby("case")[["dice", "nsd", "hd95"]].mean()


def bootstrap(x, n, seed, margin):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float((1 + np.sum(m <= -margin)) / (n + 1))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def report(ds, log=print):
    cfg = T.load(ds)
    t = cfg.triage.test
    margin = float(t.margin)
    out = {"ds": ds, "margin": margin, "heavies": {}}
    for heavy in cfg.triage.heavies:
        tri = case_dice(ds, triage_tag(heavy, cfg))
        ref = case_dice(ds, knob_tag(heavy, str(t.default_setting)))
        sp = test_dir(ds, heavy) / "test_summary.json"
        if tri is None or ref is None or not sp.exists():
            log(f"report {ds}/{heavy}: waiting for {'TRIAGE metrics' if tri is None else 'default metrics' if ref is None else 'test summary'}")
            continue
        summ = json.loads(sp.read_text())
        cases = tri.index.intersection(ref.index)
        diff = (tri.loc[cases, "dice"] - ref.loc[cases, "dice"]).to_numpy()
        lo, hi, p = bootstrap(diff, int(t.bootstrap), int(t.seed), margin)
        e = {"cases": len(cases), "dice": float(tri.loc[cases, "dice"].mean()), "default_dice": float(ref.loc[cases, "dice"].mean()), "delta": float(diff.mean()),
             "ci": [lo, hi], "p_noninferior": p, "nsd": float(tri.loc[cases, "nsd"].mean()), "default_nsd": float(ref.loc[cases, "nsd"].mean()),
             "hd95": float(np.nanmean(tri.loc[cases, "hd95"])), "default_hd95": float(np.nanmean(ref.loc[cases, "hd95"])),
             "passes": summ["passes"], "default_passes": summ["default_passes"], "no_mirror_passes": summ["no_mirror_passes"], "H2": summ["H2"]}
        knobs = {}
        for s in [str(t.default_setting), *t.knob_settings]:
            k = case_dice(ds, knob_tag(heavy, s))
            if k is not None:
                kd = (k.loc[cases, "dice"] - ref.loc[cases, "dice"]).to_numpy()
                klo, khi, _ = bootstrap(kd, int(t.bootstrap), int(t.seed), margin)
                knobs[s] = {"dice": float(k.loc[cases, "dice"].mean()), "nsd": float(k.loc[cases, "nsd"].mean()), "hd95": float(np.nanmean(k.loc[cases, "hd95"])),
                            "delta_vs_default": float(kd.mean()), "ci": [klo, khi], "passes": knob_passes(ds, heavy, s)}
        e["knobs"] = knobs
        e["H3"] = {}
        for r in ("entropy", "roi"):
            o = case_dice(ds, f"triage_{heavy}_{r}")
            if o is not None:
                dd = (tri.loc[cases, "dice"] - o.loc[cases, "dice"]).to_numpy()
                lo3, hi3, p3 = bootstrap(dd, int(t.bootstrap), int(t.seed), 0.0)
                e["H3"][r] = {"dice": float(o.loc[cases, "dice"].mean()), "delta": float(dd.mean()), "ci": [lo3, hi3], "p_superior": p3}
        rf = case_dice(ds, f"triage_{heavy}_roi_full")
        mp = test_dir(ds, heavy) / "match_roi_full_windows.jsonl"
        if rf is not None and mp.exists():
            e["roi_full"] = {"dice": float(rf.loc[cases, "dice"].mean()), "delta_vs_default": float((rf.loc[cases, "dice"] - ref.loc[cases, "dice"]).mean()),
                             "passes": float(np.mean([r["passes"] for r in read_jsonl(mp)]))}
        out["heavies"][heavy] = e
    ps = [e["p_noninferior"] for e in out["heavies"].values()]
    for e, a in zip(out["heavies"].values(), holm(ps)):
        e["p_holm"] = a
        e["H1"] = {"pass": a < 0.025, "ci_lo_pass": e["ci"][0] >= -margin, "alpha_one_sided": 0.025}
        e["H4"] = {"pass": e["H1"]["pass"] and e["passes"] <= e["no_mirror_passes"]}
    fd = T.paths(ds)["root"] / "flops"
    if (fd / "scout.json").exists():
        sc = json.loads((fd / "scout.json").read_text())["gflops"]
        for h, e in out["heavies"].items():
            if (fd / f"{h}.json").exists():
                w = json.loads((fd / f"{h}.json").read_text())["gflops"]
                e["tflops"] = {"triage": (sc + e["passes"] * w) / 1e3, "default": e["default_passes"] * w / 1e3, "no_mirror": e["no_mirror_passes"] * w / 1e3,
                               "scout": sc / 1e3, "window": w / 1e3}
    for r in ("entropy", "roi"):
        hs = [h for h, e in out["heavies"].items() if r in e["H3"]]
        for h, a in zip(hs, holm([out["heavies"][h]["H3"][r]["p_superior"] for h in hs])):
            out["heavies"][h]["H3"][r].update({"p_holm": a, "pass": a < 0.025})
    write_json(T.paths(ds)["root"] / "test" / "report.json", out)
    for heavy, e in out["heavies"].items():
        log(f"report {ds}/{heavy}: TRIAGE {e['dice']:.4f} vs default {e['default_dice']:.4f}, delta {e['delta']:+.4f} [{e['ci'][0]:+.4f}, {e['ci'][1]:+.4f}], "
            f"p(Holm) {e['p_holm']:.2g}: H1 {'PASS' if e['H1']['pass'] else 'FAIL'}; passes {e['passes']:.1f} vs {e['default_passes']:.0f} "
            f"(H2 {'PASS' if e['H2']['pass'] else 'FAIL'}), no-mirror heavy {e['no_mirror_passes']:.1f} (H4 {'PASS' if e['H4']['pass'] else 'FAIL'})"
            + (f"; TFLOPs/vol {e['tflops']['triage']:.1f} vs {e['tflops']['default']:.0f}" if "tflops" in e else ""))
        for s, k in e["knobs"].items():
            log(f"   heavy {s:10s} Dice {k['dice']:.4f} ({k['delta_vs_default']:+.4f} vs default)")
        for r, k in e["H3"].items():
            log(f"   H3 vs {r:8s} at matched passes: {r} Dice {k['dice']:.4f}, risk minus {r} {k['delta']:+.4f} [{k['ci'][0]:+.4f}, {k['ci'][1]:+.4f}]"
                + (f", p(Holm) {k['p_holm']:.2g} {'PASS' if k['pass'] else 'FAIL'}" if "p_holm" in k else ""))
        if "roi_full" in e:
            k = e["roi_full"]
            log(f"   ROI-crop cascade: Dice {k['dice']:.4f} ({k['delta_vs_default']:+.4f} vs default) with {k['passes']:.0f} passes")
    return out
