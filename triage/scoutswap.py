"""PLAN 4c A2 (ablation, post hoc): the locked TRIAGE point with the CNN scout's posterior in place of the Mamba scout's, on test.

Everything except the light posterior is the locked headline run (test_spec.json of the v1 lock, which v1.2 equals on BraTS and AMOS):
heavy model, windows grid, price, taper, kappa, beta, floors. Only the selected kappa and beta are run.
  python -m triage.scoutswap test <ds> <heavy> [variant]    # GPU, heavy env worker
  python -m triage.scoutswap report <ds> <heavy> [variant]  # after `scout evaluate --tags triage_<heavy>_scout<variant> scout_<variant>`
"""
import json
import subprocess
import sys

import numpy as np

from triage.envs import env_python
from scout import config as C
from scout.io import read_jsonl, write_json
from scout.timing import write_done
from triage import config as T
from triage.heavy.run import heavy_env, pick_gpu
from triage.knobs import knob_tag
from triage.sim import scout_probs, scout_temperature
from triage.test import bootstrap, case_dice, test_dir


def tag(heavy, variant):
    return f"triage_{heavy}_scout{variant}"


def out_dir(ds, heavy, variant):
    return T.paths(ds)["root"] / f"scoutswap_{variant}" / heavy


def write_light_variant(ds, ids, variant):
    d = C.work_root() / "data" / "triage" / ds / f"light_{variant}"
    d.mkdir(parents=True, exist_ok=True)
    temp = scout_temperature(ds, variant)
    for cid in ids:
        f = d / f"{cid}.npy"
        if not f.exists():
            np.save(f, scout_probs(ds, cid, temp, variant).numpy().astype(np.float16))
    return d


def run(ds, heavy, variant="conv", gpu=None, log=print):
    cfg = T.load(ds)
    spec = json.loads((test_dir(ds, heavy) / "test_spec.json").read_text())
    ids = [c["case"] for c in spec["cases"]]
    ld = write_light_variant(ds, ids, variant)
    d = out_dir(ds, heavy, variant)
    d.mkdir(parents=True, exist_ok=True)
    pred = C.paths(ds)["results"] / tag(heavy, variant) / "predictions"
    s = spec["save"]
    spec.update({"out": str(d / "test_rows.jsonl"), "kappas": [float(s["kappa"])], "betas": [float(s["beta"])], "save": {**s, "dir": str(pred)},
                 "cases": [{**c, "light": str(ld / f"{c['case']}.npy")} for c in spec["cases"]]})
    sp = d / "test_spec.json"
    sp.write_text(json.dumps(spec))
    h = cfg.triage.heavies[heavy]
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    log(f"scoutswap {ds}/{heavy}/{variant}: {len(ids)} test cases on GPU {g}, locked point {s}")
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": tag(heavy, variant), "variant": variant, "point": s}, extra={"tag": tag(heavy, variant), "cases": ids})
        log(f"scoutswap {ds}/{heavy}/{variant}: {len(ids)} predictions in {pred}")


def report(ds, heavy, variant="conv", log=print):
    cfg = T.load(ds)
    t = cfg.triage.test
    wins = read_jsonl(out_dir(ds, heavy, variant) / "test_rows_windows.jsonl")
    ref = case_dice(ds, knob_tag(heavy, "tta1_s0.5"))
    out = {"ds": ds, "heavy": heavy, "variant": variant, "passes": float(np.mean([w["saved_passes"] for w in wins])),
           "windows": float(np.mean([w["saved_k"] for w in wins])), "default_passes": float(np.mean([w["default_passes"] for w in wins]))}
    for k, tg in (("swap", tag(heavy, variant)), ("headline", f"triage_{heavy}_{t.router}_{t.point}"), ("scout", f"scout_{variant}"), ("scout_mamba", "scout_only")):
        a = case_dice(ds, tg)
        if a is None:
            continue
        c = a.index.intersection(ref.index)
        x = (a.loc[c, "dice"] - ref.loc[c, "dice"]).to_numpy()
        lo, hi, p = bootstrap(x, int(t.bootstrap), int(t.seed), float(t.margin))
        out[k] = {"tag": tg, "cases": len(c), "dice": float(a.loc[c, "dice"].mean()), "delta": float(x.mean()), "ci": [lo, hi], "p_noninferior": p}
    out["heavy_tta"] = float(ref["dice"].mean())
    write_json(out_dir(ds, heavy, variant) / "report.json", out)
    log(f"scoutswap {ds}/{heavy}/{variant}: " + ", ".join(f"{k} {v['dice']:.4f} ({v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}])"
                                                         for k, v in out.items() if isinstance(v, dict)) + f"; {out['passes']:.1f} passes")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    v = a[3] if len(a) > 3 else "conv"
    (run if a[0] == "test" else report)(a[1], a[2], v)
