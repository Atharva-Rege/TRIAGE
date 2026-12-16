"""EXPLORATORY (not pre-registered, not in the Holm family): AMOS SegResNet (MONAI) arm on FLARE22 (2026-11-25).
Same cohort, LAS files, scout outputs, endpoint (13 mapped classes, project convention) and comparator setting (tta1_s0.5) as the registered
FLARE22 test (triage/external.py, results/external/flare22/PLAN.md), at the locked AMOS v1.2 SegResNet point (results/triage/locks/v12.json).
Outputs only under results/external/flare22/exploratory_segresnet/; the registered PLAN.md / summary.json / per_volume.csv are not touched.
Run: `python -I scripts/ext_launch.py triage.external_segresnet <run|tta|evaluate|report>` (run/report/evaluate: scout env; tta: monai env)."""
import json
import subprocess
import sys
import time

import numpy as np

from scout import config as C
from triage import external as X

HEAVY = "segresnet"
DS = "amos"
OUT = X.OUT / "exploratory_segresnet"
GPU = 0
NAMES = ["spleen", "right_kidney", "left_kidney", "gallbladder", "esophagus", "liver", "stomach", "aorta", "ivc", "pancreas", "right_adrenal",
         "left_adrenal", "duodenum"]


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def run():
    from triage.envs import env_python
    from triage import config as T
    from triage.fit import fit_dir
    from triage.heavy.run import heavy_env
    from triage.pipeline import META_KEYS
    from triage.test12 import check12

    cfg = T.load(DS)
    rec, sel = check12(DS, HEAVY)
    taper = float(sel["taper"])
    lams = json.loads((fit_dir(DS, HEAVY) / "fit_spec.json").read_text())["lambdas"][str(taper)]
    if abs(float(lams[int(sel["lam_i"])]) - float(sel["lam"])) > 1e-12 * max(1.0, abs(float(sel["lam"]))):
        raise RuntimeError("lambda index does not match the fit grid")
    h = cfg.triage.heavies[HEAVY]
    OUT.mkdir(parents=True, exist_ok=True)
    fl = X.floors_amos()
    spec = {"mode": "test", "ds": DS, "model_dir": str(T.heavy_model_dir(DS, HEAVY, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(OUT / "test_rows.jsonl"), "router": str(cfg.triage.test.router), "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step),
            "k_max": int(cfg.triage.fit.k_max), "tapers": [taper], "lambdas": {str(taper): lams},
            "kappas": [float(sel["kappa"])], "betas": [float(sel["beta"])], "check_cpu_export": False, "n_classes": 16, "floors": fl.tolist(),
            "save": {"taper": taper, "lam_i": int(sel["lam_i"]), "kappa": float(sel["kappa"]), "beta": float(sel["beta"]), "dir": str(OUT / "pred_triage")},
            "cases": [{"case": c, "images": [str(X.image_path(c))], "gt": str(X.label_path(c)), "light": str(X.DATA / "scout" / f"{c}.npy"),
                       "meta": {k: X.meta(c)[k] for k in META_KEYS}, "phi": [1.0] * len(fl)} for c in X.ORDER]}
    sp = OUT / "test_spec.json"
    sp.write_text(json.dumps(spec))
    (OUT / "lock_used.json").write_text(json.dumps({"lock": "results/triage/locks/v12.json", "created": rec["created"], "selected": sel}, indent=1))
    log(f"run segresnet: {len(X.ORDER)} cases, tau {taper} kappa {sel['kappa']:g} beta {sel['beta']:g} lambda {sel['lam']:.4g} (index {sel['lam_i']})")
    rc = subprocess.run([env_python(h.env), "-I", str(C.ROOT / "scripts" / "ext_launch.py"), "triage.heavy.worker", str(sp)],
                        env=heavy_env(DS, HEAVY, GPU, cfg), cwd=str(OUT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    log("run segresnet: done")


def tta(setting="tta1_s0.5"):
    """Comparator, same loop as triage.heavy.segresnet.predict (sliding window, gaussian, overlap 1 - step, mirroring) on the FLARE22 LAS files.
    Run inside the monai env with CUDA_VISIBLE_DEVICES=0."""
    import os

    import torch
    from monai.inferers import sliding_window_inference

    from triage.heavy.segresnet import SETTINGS, model_dir
    from triage.heavy.monai_heavy import MonaiHeavy
    from triage.heavy.nibio import NibIO

    mirror, step = SETTINGS[setting]
    out = OUT / f"pred_{setting}"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in X.ORDER if not (out / f"{c}.nii.gz").exists()]
    heavy = MonaiHeavy(model_dir(DS), 0, "cuda", "checkpoint_final.pth")
    io = NibIO()
    times = {}
    for c in todo:
        t0 = time.time()
        img, props = heavy.read([str(X.image_path(c))])
        x, props = heavy.preprocess(img, props)
        with torch.inference_mode():
            lg = sliding_window_inference(x[None].to(heavy.device), heavy.patch, 1, heavy.predictor(bool(mirror)), overlap=1.0 - step, mode="gaussian",
                                          sigma_scale=0.125)[0]
            seg = heavy.export_gpu(lg, props)
        tmp = out / f".{c}.tmp.nii.gz"
        io.write_seg(seg, tmp, props)
        os.replace(tmp, out / f"{c}.nii.gz")
        times[c] = time.time() - t0
        log(f"tta segresnet/{setting}: {c} {times[c]:.1f}s")
        del lg, x
    (out / "_wall.json").write_text(json.dumps({"cases": len(todo), "mirror": mirror, "step": step, "per_case": times}))


def evaluate():
    import csv
    from concurrent.futures import ProcessPoolExecutor

    from scout.io import read_jsonl

    wf = OUT / "test_rows_windows.jsonl"
    wins = {w["case"]: w for w in read_jsonl(wf) if "case" in w} if wf.exists() else {}
    rows = []
    for m in ("triage", "tta1_s0.5"):
        d = OUT / f"pred_{m}"
        cases = [c for c in X.ORDER if (d / f"{c}.nii.gz").exists()]
        with ProcessPoolExecutor(6) as ex:
            dices = list(ex.map(X._eval_one, [(c, d / f"{c}.nii.gz") for c in cases]))
        for c, dc in zip(cases, dices):
            w = wins.get(c, {})
            rows.append({"case": c, "heavy": HEAVY, "method": m, "mean_dice": float(np.mean(dc)),
                         "passes": w.get("saved_passes") if m == "triage" else w.get("default_passes"), **{f"dice_{n}": v for n, v in zip(NAMES, dc)}})
    with open(OUT / "per_volume_EXPLORATORY.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    log(f"evaluate segresnet: {len(rows)} rows")


def report():
    import csv

    from scout.io import read_jsonl
    from triage.test import bootstrap

    rows = list(csv.DictReader(open(OUT / "per_volume_EXPLORATORY.csv")))
    a = {r["case"]: r for r in rows if r["method"] == "triage"}
    b = {r["case"]: r for r in rows if r["method"] == "tta1_s0.5"}
    cases = [c for c in X.ORDER if c in a and c in b]
    x = np.array([float(a[c]["mean_dice"]) - float(b[c]["mean_dice"]) for c in cases])
    lo, hi, p = bootstrap(x, 5000, 0, 0.005)
    k0 = {}
    for r in read_jsonl(OUT / "test_rows.jsonl"):
        if r.get("k") == 0 and r["case"] not in k0:
            k0[r["case"]] = float(np.mean(r["dice"][:13]))
    pc = {n: float(np.mean([float(a[c][f"dice_{n}"]) - float(b[c][f"dice_{n}"]) for c in cases])) for n in NAMES}
    out = {"status": "EXPLORATORY: not pre-registered, not part of the Holm family of results/external/flare22/PLAN.md; p is unadjusted and descriptive",
           "heavy": HEAVY, "lock": "results/triage/locks/v12.json (amos/segresnet)", "cases": len(cases),
           "triage_dice": float(np.mean([float(a[c]["mean_dice"]) for c in cases])), "heavy_tta_dice": float(np.mean([float(b[c]["mean_dice"]) for c in cases])),
           "mean_diff": float(x.mean()), "ci95": [lo, hi], "p_one_sided_unadjusted": p, "median_diff": float(np.median(x)),
           "triage_passes_mean": float(np.mean([float(a[c]["passes"]) for c in cases])), "heavy_tta_passes_mean": float(np.mean([float(b[c]["passes"]) for c in cases])),
           "scout_alone_dice": float(np.mean([k0[c] for c in cases if c in k0])), "per_class_diff": pc, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    (OUT / "summary_EXPLORATORY.json").write_text(json.dumps(out, indent=1))
    log(f"report segresnet (EXPLORATORY): n {len(cases)} TRIAGE {out['triage_dice']:.4f} vs heavy TTA {out['heavy_tta_dice']:.4f}, diff {x.mean()*100:+.2f} "
        f"[{lo*100:+.2f}, {hi*100:+.2f}], p {p:.4f} (unadjusted), median {np.median(x)*100:+.2f}, passes {out['triage_passes_mean']:.1f} vs "
        f"{out['heavy_tta_passes_mean']:.0f}, scout {out['scout_alone_dice']:.4f}")


if __name__ == "__main__":
    {"run": run, "tta": tta, "evaluate": evaluate, "report": report}[sys.argv[1]](*sys.argv[2:])
