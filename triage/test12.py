import json
import subprocess
import sys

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
from triage.gain import class_floors
from triage.heavy.run import heavy_env, pick_gpu, raw_images
from triage.knobs import knob_tag
from triage.lock import plan_gates_sha, sha
from triage.pipeline import META_KEYS, write_light
from triage.test import bootstrap, case_dice

LOCKS = C.ROOT / "results" / "triage" / "locks"


def v12_entry(ds, heavy):
    for p in (LOCKS / "v12.json", LOCKS / f"v12_{ds}_{heavy}.json"):
        if p.exists():
            rec = json.loads(p.read_text())
            if heavy in rec["pairs"].get(ds, {}):
                return rec, rec["pairs"][ds][heavy]
    raise FileNotFoundError(f"no v1.2 lock for {ds}/{heavy}")


def check12(ds, heavy):
    rec, e = v12_entry(ds, heavy)
    sel_path = T.paths(ds)["root"] / "fit12" / heavy / "select.json"
    bad = []
    if sha(sel_path) != e["select_sha256"]:
        bad.append(str(sel_path))
    if sha(fit_dir(ds, heavy) / "fit_rows.jsonl") != e["fit_rows_sha256"]:
        bad.append("fit rows")
    if plan_gates_sha() != rec["plan_gates_sha256"]:
        bad.append("PLAN.md section 7")
    if bad:
        raise RuntimeError(f"v1.2 lock check failed for {ds}/{heavy}: {', '.join(bad)}")
    if e["selected"] is None:
        raise RuntimeError(f"v1.2 has no feasible operating point for {ds}/{heavy}; not run (PLAN 4c.10)")
    return rec, e["selected"]


def tag12(heavy):
    return f"triage_{heavy}_v12"


def run_test12(ds, heavy, gpu=None, log=print):
    cfg = T.load(ds)
    rec, sel = check12(ds, heavy)
    taper = float(sel["taper"])
    lams = json.loads((fit_dir(ds, heavy) / "fit_spec.json").read_text())["lambdas"][str(taper)]
    if abs(float(lams[int(sel["lam_i"])]) - float(sel["lam"])) > 1e-12 * max(1.0, abs(float(sel["lam"]))):
        raise RuntimeError(f"v1.2 {ds}/{heavy}: lambda index {sel['lam_i']} does not match the fit grid")
    h = cfg.triage.heavies[heavy]
    split = load_splits(ds, cfg)
    idx = load_index(ds, cfg)
    ids = split["test"]
    d = T.paths(ds)["root"] / "test12" / heavy
    d.mkdir(parents=True, exist_ok=True)
    pred = C.paths(ds)["results"] / tag12(heavy) / "predictions"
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
    log(f"test12 {ds}/{heavy}: {len(ids)} test cases on GPU {g}, v1.2 tau {taper} kappa {sel['kappa']:g} beta {sel['beta']:g} lambda {sel['lam']:.4g}")
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": tag12(heavy), "lock": rec["created"], "selected": sel}, extra={"tag": tag12(heavy), "cases": ids})
        log(f"test12 {ds}/{heavy}: all {len(ids)} predictions written to {pred}")


def report12(ds, heavy, log=print):
    cfg = T.load(ds)
    d = T.paths(ds)["root"] / "test12" / heavy
    wins = read_jsonl(d / "test_rows_windows.jsonl")
    a, b = case_dice(ds, tag12(heavy)), case_dice(ds, knob_tag(heavy, "tta1_s0.5"))
    if a is None or b is None:
        raise RuntimeError(f"report12 {ds}/{heavy}: evaluate {tag12(heavy)} first")
    c = a.index.intersection(b.index)
    x = (a.loc[c, "dice"] - b.loc[c, "dice"]).to_numpy()
    t = cfg.triage.test
    lo, hi, p = bootstrap(x, int(t.bootstrap), int(t.seed), float(t.margin))
    passes = float(np.mean([w["saved_passes"] for w in wins]))
    default = float(np.mean([w["default_passes"] for w in wins]))
    out = {"ds": ds, "heavy": heavy, "cases": len(c), "dice": float(a.loc[c, "dice"].mean()), "default_dice": float(b.loc[c, "dice"].mean()),
           "delta": float(x.mean()), "ci": [lo, hi], "p_noninferior": p, "H1_unadjusted": bool(p < 0.025), "passes": passes, "default_passes": default,
           "windows": float(np.mean([w["saved_k"] for w in wins]))}
    write_json(d / "report12.json", out)
    log(f"report12 {ds}/{heavy}: v1.2 {out['dice']:.4f} vs heavy {out['default_dice']:.4f}, delta {out['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
        f"p {p:.3f}, {passes:.1f} vs {default:.0f} passes, {out['windows']:.1f} windows")
    return out


if __name__ == "__main__":
    (run_test12 if sys.argv[1] == "test" else report12)(sys.argv[2], sys.argv[3])
