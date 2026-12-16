"""Fallback operating point for pairs where v1.2 declines (no setting within tolerance on validation): KiTS23 and Pancreas U-Mamba, Liver nnU-Net.

Post hoc, one rule for every such pair: among all validation (tau, kappa, beta, lambda) points, the highest present-class Dice, ties to fewer
passes. Then the same test run and report as triage.test12, written to test12fb/<heavy>, tag triage_<heavy>_v12fb.
  python -m triage.fallback12 select <ds> <heavy>
  python -m triage.fallback12 test <ds> <heavy>
  python -m triage.fallback12 report <ds> <heavy>     # after: scout evaluate --ds <ds> --tags triage_<heavy>_v12fb
"""
import json
import subprocess
import sys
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
from triage.fit import fit_dir
from triage.fit12 import heavy_job, presence, scores
from triage.gain import class_floors
from triage.heavy.run import heavy_env, pick_gpu, raw_images
from triage.knobs import knob_tag
from triage.pipeline import META_KEYS, write_light
from triage.test import bootstrap, case_dice


def tag(heavy):
    return f"triage_{heavy}_v12fb"


def out_dir(ds, heavy):
    return T.paths(ds)["root"] / "test12fb" / heavy


def select(ds, heavy, log=print):
    cfg = T.load(ds)
    ids = load_splits(ds, cfg)["val"]
    rows = {(r["case"], r["taper"], r["lam_i"], r["kappa"], r["beta"]): r for r in read_jsonl(fit_dir(ds, heavy) / "fit_rows.jsonl")}
    cases = sorted({k[0] for k in rows} & set(ids))
    with ProcessPoolExecutor(8) as ex:
        hd = dict(ex.map(heavy_job, [(ds, heavy, c) for c in cases]))
    H = np.array([hd[c] for c in cases])
    P = np.stack([presence(ds, cfg, c, H.shape[1]) for c in cases])
    h_pres, h_afp = scores(H, P)
    best = None
    for taper, li, kappa, beta in sorted({k[1:] for k in rows}):
        per = [rows.get((c, taper, li, kappa, beta)) for c in cases]
        if any(p is None for p in per):
            continue
        D = np.array([p["dice"] for p in per])
        pres, afp = scores(D, P)
        e = {"taper": taper, "kappa": kappa, "beta": beta, "lam": per[0]["lam"], "lam_i": li, "present_delta": pres - h_pres, "afp": afp,
             "passes": float(np.mean([p["passes"] for p in per])), "windows": float(np.mean([p["k"] for p in per]))}
        if best is None or (-e["present_delta"], e["passes"]) < (-best["present_delta"], best["passes"]):
            best = e
    d = T.paths(ds)["root"] / "fit12" / heavy
    write_json(d / "fallback.json", {"ds": ds, "heavy": heavy, "rule": "fallback: highest validation present-class Dice, ties to fewer passes",
                                     "heavy_present_dice": h_pres, "heavy_afp": h_afp, "selected": best})
    log(f"fallback {ds}/{heavy}: tau {best['taper']} kappa {best['kappa']:g} beta {best['beta']:g} lambda index {best['lam_i']}: "
        f"{best['passes']:.1f} passes, present delta {best['present_delta']:+.4f}")
    return best


def test(ds, heavy, gpu=None, log=print):
    cfg = T.load(ds)
    sel = json.loads((T.paths(ds)["root"] / "fit12" / heavy / "fallback.json").read_text())["selected"]
    taper = float(sel["taper"])
    lams = json.loads((fit_dir(ds, heavy) / "fit_spec.json").read_text())["lambdas"][str(taper)]
    h = cfg.triage.heavies[heavy]
    split = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    ids = split["test"]
    d = out_dir(ds, heavy)
    d.mkdir(parents=True, exist_ok=True)
    pred = C.paths(ds)["results"] / tag(heavy) / "predictions"
    floors = class_floors([load_meta(cfg, c) for c in split["train"]], ds, float(cfg.triage.sim.floor_percentile))
    ld = write_light(ds, ids)
    spec = {"mode": "test", "ds": ds, "model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(d / "test_rows.jsonl"), "router": str(cfg.triage.test.router), "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step),
            "k_max": int(cfg.triage.fit.k_max), "tapers": [taper], "lambdas": {str(taper): lams},
            "kappas": [float(sel["kappa"])], "betas": [float(sel["beta"])], "check_cpu_export": False,
            "n_classes": 4 if ds == "brats" else len(idx["classes"]), "floors": floors.tolist(),
            "save": {"taper": taper, "lam_i": int(sel["lam_i"]), "kappa": float(sel["kappa"]), "beta": float(sel["beta"]), "dir": str(pred)},
            "cases": [{"case": c, "images": raw_images(ds, heavy, c, "test", cfg), "gt": str(idx["cases"][c]["label"]), "light": str(ld / f"{c}.npy"),
                       "meta": {k: load_meta(cfg, c)[k] for k in META_KEYS}, "phi": [1.0] * len(floors)} for c in ids]}
    sp = d / "test_spec.json"
    sp.write_text(json.dumps(spec))
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    log(f"fallback test {ds}/{heavy}: {len(ids)} test cases on GPU {g}")
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": tag(heavy), "selected": sel}, extra={"tag": tag(heavy), "cases": ids})


def report(ds, heavy, log=print):
    cfg = T.load(ds)
    d = out_dir(ds, heavy)
    wins = read_jsonl(d / "test_rows_windows.jsonl")
    a, b = case_dice(ds, tag(heavy)), case_dice(ds, knob_tag(heavy, "tta1_s0.5"))
    c = a.index.intersection(b.index)
    x = (a.loc[c, "dice"] - b.loc[c, "dice"]).to_numpy()
    t = cfg.triage.test
    lo, hi, p = bootstrap(x, int(t.bootstrap), int(t.seed), float(t.margin))
    out = {"ds": ds, "heavy": heavy, "cases": len(c), "dice": float(a.loc[c, "dice"].mean()), "default_dice": float(b.loc[c, "dice"].mean()),
           "delta": float(x.mean()), "ci": [lo, hi], "p_noninferior": p, "passes": float(np.mean([w["saved_passes"] for w in wins])),
           "default_passes": float(np.mean([w["default_passes"] for w in wins])), "windows": float(np.mean([w["saved_k"] for w in wins]))}
    write_json(d / "report.json", out)
    log(f"fallback {ds}/{heavy}: {out['dice']:.4f} vs heavy {out['default_dice']:.4f}, delta {out['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
        f"{out['passes']:.1f} vs {out['default_passes']:.0f} passes")
    return out


if __name__ == "__main__":
    {"select": select, "test": test, "report": report}[sys.argv[1]](sys.argv[2], sys.argv[3])
