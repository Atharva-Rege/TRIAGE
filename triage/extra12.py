"""Ablation and router comparisons at the v1.2 operating point, for pairs whose v1.2 selection differs from v1 (KiTS23 nnU-Net, TotalSegmentator).

Post hoc, test. Same worker and specs as triage.test12 (ablation: the locked tau and lambda, kappa in {0, kappa*, inf} x beta in {beta*, 0}, nothing
saved) and triage.test.run_match (routers given, per volume, v1.2's number of windows and mirrored windows).
  python -m triage.extra12 ablate <ds> <heavy>
  python -m triage.extra12 match <ds> <heavy> <router>     # then: scout evaluate --ds <ds> --tags triage_<heavy>_v12_<router>
"""
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from triage.envs import env_python
from scout import config as C
from scout.data.splits import load_splits
from scout.io import read_jsonl
from scout.timing import write_done
from triage import config as T
from triage.heavy.run import heavy_env, pick_gpu
from triage.test import roi_job, uniq
from triage.test12 import check12, tag12


def d12(ds, heavy):
    return T.paths(ds)["root"] / "test12" / heavy


def worker(ds, heavy, spec_path, gpu, log):
    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    g = pick_gpu(float(cfg.triage.heavy.min_free_gb), gpu, log=log)
    log(f"{spec_path.name} {ds}/{heavy} on GPU {g}")
    rc = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(spec_path)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")


def ablate(ds, heavy, gpu=None, log=print):
    _, sel = check12(ds, heavy)
    d = d12(ds, heavy)
    spec = json.loads((d / "test_spec.json").read_text())
    t = float(sel["taper"])
    spec.pop("save", None)
    spec.update({"out": str(d / "ablation_rows.jsonl"), "lambdas": {str(t): [float(sel["lam"])]},
                 "kappas": uniq([0.0, float(sel["kappa"]), 1e9]), "betas": uniq([float(sel["beta"]), 0.0])})
    sp = d / "ablation_spec.json"
    sp.write_text(json.dumps(spec))
    worker(ds, heavy, sp, gpu, log)


def match(ds, heavy, router, gpu=None, log=print):
    cfg = T.load(ds)
    _, sel = check12(ds, heavy)
    d = d12(ds, heavy)
    test = json.loads((d / "test_spec.json").read_text())
    wins = {w["case"]: w for w in read_jsonl(d / "test_rows_windows.jsonl")}
    ids = [c["case"] for c in test["cases"]]
    if not all(c in wins for c in ids):
        raise RuntimeError(f"match12 {ds}/{heavy}: the v1.2 test run is incomplete")
    boxes = {}
    if router.startswith("roi"):
        with ProcessPoolExecutor(int(cfg.triage.sim.workers)) as ex:
            boxes = dict(ex.map(roi_job, [(ds, c, float(cfg.triage.sim.roi_margin_mm)) for c in ids]))
    tag = f"{tag12(heavy)}_{router}"
    pred = C.paths(ds)["results"] / tag / "predictions"
    spec = {"mode": "match", "ds": ds, "model_dir": test["model_dir"], "fold": test["fold"], "reserve_gb": test["reserve_gb"],
            "out": str(d / f"match_{router}.jsonl"), "router": router, "pool": test["pool"], "step": test["step"],
            "taper": float(sel["taper"]), "beta": float(sel["beta"]), "n_classes": test["n_classes"], "floors": test["floors"], "save_dir": str(pred),
            "cases": [{**{k: c[k] for k in ("case", "images", "gt", "light", "meta")}, "roi": boxes.get(c["case"]),
                       "match": {"k": wins[c["case"]]["saved_k"], "m": wins[c["case"]]["saved_mirrored"]}} for c in test["cases"]]}
    sp = d / f"match_{router}_spec.json"
    sp.write_text(json.dumps(spec))
    worker(ds, heavy, sp, gpu, log)
    rows = read_jsonl(d / f"match_{router}_windows.jsonl")
    split = load_splits(ds, cfg)
    if all((pred / f"{c}.nii.gz").exists() for c in split["test"]):
        write_done(pred.parent, {"tag": tag, "router": router, "selected": sel}, extra={"tag": tag, "cases": split["test"]})
    log(f"match12 {ds}/{heavy}/{router}: {len(rows)} cases, Dice (in worker) {np.mean([r['saved_dice'] for r in rows]):.4f}, "
        f"{np.mean([r['passes'] for r in rows]):.1f} passes per volume")


if __name__ == "__main__":
    a = sys.argv[1:]
    ablate(a[1], a[2]) if a[0] == "ablate" else match(a[1], a[2], a[3])
