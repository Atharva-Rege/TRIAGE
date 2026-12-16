"""Grid-family completion of the v1.2 selection, so that TRIAGE has an operating point for every heavy model on every dataset.

Why v1.2 declined (KiTS23 and Pancreas U-Mamba, Liver nnU-Net): its candidate windows are free-placed on the scout grid, capped at
k_max = 48, fused with a Tukey profile in probability space. Its curve does not end at the heavy model (KiTS needs ~324 windows; at 48
windows x 8 mirrors the fused Dice is still 0.8 to 1.8 points below heavy TTA), so on small-lesion pairs no setting had a stable A+ tail.

Rule (one rule, all pairs): the v1.2 A+ stable rule (triage/fit12.select12) is applied first to the free-placed family. Only if it has no
point, the SAME rule is applied to the heavy-grid family (triage/heavy/v13.py: the heavy's own step-0.5 windows, its Gaussian, logit
fusion). That family ends at all windows with all mirrors, which reproduces the heavy's default inference (validation present-class Dice
within 0.001 points on all 13 pairs), so its last point always meets A+ and a point always exists. Worst case TRIAGE = heavy TTA.
Pairs where v1.2 already had a point are unchanged.
  python -m triage.grid12 select <ds> <heavy>      # fit13 rows must exist (python -m triage.fit13 <ds> <heavy> fit)
  python -m triage.grid12 lock|test|report <ds> <heavy>
  python -m triage.grid12 all [ds ...]             # every pair where v1.2 declines: select, lock, test, evaluate, report
Tag triage_<heavy>_grid; outputs results/triage/<ds>/fit12/<heavy>/grid.json, test12g/<heavy>/, locks/grid_<ds>_<heavy>.json.
"""
import json
import subprocess
import sys
import time

import numpy as np

from scout import config as C
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from scout.timing import write_done
from triage import config as T
from triage.fit13 import LOCKS, d13, launch, spec13
from triage.knobs import knob_tag
from triage.lock import code_sha, plan_gates_sha, sha
from triage.test import bootstrap, case_dice

RULE = ("v1.2 A+ stable rule (present-class Dice >= heavy + tol and absent-class FP <= heavy, for lambda* and every smaller lambda; "
        "cheapest passes) on the free-placed family; if it has no point, the same rule on the heavy-grid family, whose last point is the heavy")


def tag(heavy):
    return f"triage_{heavy}_grid"


def sel_path(ds, heavy):
    return T.paths(ds)["root"] / "fit12" / heavy / "grid.json"


def lock_path(ds, heavy):
    return LOCKS / f"grid_{ds}_{heavy}.json"


def declined12(ds, heavy):
    p = T.paths(ds)["root"] / "fit12" / heavy / "select.json"
    return p.exists() and json.loads(p.read_text()).get("selected") is None


def select(ds, heavy, log=print):
    cfg = T.load(ds)
    tol = float(cfg.triage.fit.tolerance)
    if not declined12(ds, heavy):
        raise RuntimeError(f"grid12 {ds}/{heavy}: v1.2 has a point (or no select.json); the grid family is not used")
    s13 = json.loads((d13(ds, heavy) / "select.json").read_text())  # curves from triage.fit13.select13 (all val cases, heavy reference)
    h_afp = s13["heavy_afp"]
    best = None
    for key, cur in s13["curves"].items():
        kappa, beta = (float(v) for v in key.split("_"))
        cur = sorted(cur, key=lambda e: -e["lam"])
        ok = [e["present_delta"] >= tol and e["afp"] <= h_afp for e in cur]
        i = next((i for i in range(len(cur)) if all(ok[i:])), None)
        if i is None:
            continue
        cand = {"family": "heavy_grid", "kappa": kappa, "beta": beta, **cur[i]}
        if best is None or (cand["passes"], -cand["present_delta"]) < (best["passes"], -best["present_delta"]):
            best = cand
    if best is None:  # cannot happen while the last point reproduces the heavy; fail loudly instead of declining
        raise RuntimeError(f"grid12 {ds}/{heavy}: no heavy-grid point meets A+; check that the fit13 curve ends at all windows")
    out = {"ds": ds, "heavy": heavy, "rule": RULE, "tolerance": tol, "cases": s13["cases"], "heavy_present_dice": s13["heavy_present_dice"],
           "heavy_afp": h_afp, "fit13_select_sha256": sha(d13(ds, heavy) / "select.json"), "selected": best}
    write_json(sel_path(ds, heavy), out)
    log(f"grid12 {ds}/{heavy}: kappa {best['kappa']:g} beta {best['beta']:g} lambda {best['lam']:.4g} (index {best['lam_i']}): {best['windows']:.1f} windows, "
        f"{best['passes']:.1f} passes, present delta {best['present_delta']:+.4f}, AFP {best['afp']} vs heavy {h_afp}")
    return out


def lock(ds, heavy, log=print):
    p = lock_path(ds, heavy)
    if p.exists():
        raise FileExistsError(f"{p} exists; the grid lock is written once")
    sp = sel_path(ds, heavy)
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "rule": RULE, "plan_gates_sha256": plan_gates_sha(), "code_sha256": code_sha(),
           "config_sha256": sha(C.CONFIG_DIR / "triage.yaml"), "v13_config_sha256": sha(C.CONFIG_DIR / "triage_v13.yaml"),
           "pairs": {ds: {heavy: {"selected": json.loads(sp.read_text())["selected"], "select_sha256": sha(sp),
                                  "fit_rows_sha256": sha(d13(ds, heavy) / "fit_rows.jsonl")}}}}
    write_json(p, rec)
    log(f"grid12 lock {ds}/{heavy}: written {p}")
    return rec


def check(ds, heavy):
    rec = json.loads(lock_path(ds, heavy).read_text())
    e = rec["pairs"][ds][heavy]
    bad = [n for n, a, b in (("select", sha(sel_path(ds, heavy)), e["select_sha256"]), ("fit rows", sha(d13(ds, heavy) / "fit_rows.jsonl"), e["fit_rows_sha256"]),
                             ("triage_v13.yaml", sha(C.CONFIG_DIR / "triage_v13.yaml"), rec["v13_config_sha256"])) if a != b]
    if bad:
        raise RuntimeError(f"grid lock check failed for {ds}/{heavy}: {', '.join(bad)}")
    return rec, e["selected"]


def test(ds, heavy, gpu=None, log=print):
    rec, sel = check(ds, heavy)
    d = d13(ds, heavy, "test12g")
    pred = C.paths(ds)["results"] / tag(heavy) / "predictions"
    save = {"lam": float(sel["lam"]), "kappa": float(sel["kappa"]), "beta": float(sel["beta"]), "dir": str(pred)}
    cfg, h, ids, spec = spec13(ds, heavy, "test", "test13", d / "test_rows.jsonl", save)
    sp = d / "test_spec.json"
    sp.write_text(json.dumps(spec))
    log(f"grid12 test {ds}/{heavy}: {len(ids)} test cases, kappa {sel['kappa']:g} beta {sel['beta']:g} lambda {sel['lam']:.4g}")
    launch(ds, heavy, cfg, h, sp, gpu, log)
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": tag(heavy), "lock": rec["created"], "selected": sel}, extra={"tag": tag(heavy), "cases": ids})


def report(ds, heavy, log=print):
    cfg = T.load(ds)
    d = d13(ds, heavy, "test12g")
    info = {w["case"]: w for w in read_jsonl(d / "test_rows_windows.jsonl")}
    a, b = case_dice(ds, tag(heavy)), case_dice(ds, knob_tag(heavy, "tta1_s0.5"))
    if a is None or b is None:
        raise RuntimeError(f"grid12 report {ds}/{heavy}: evaluate {tag(heavy)} first")
    c = a.index.intersection(b.index)
    x = (a.loc[c, "dice"] - b.loc[c, "dice"]).to_numpy()
    t = cfg.triage.test
    lo, hi, p = bootstrap(x, int(t.bootstrap), int(t.seed), float(t.margin))
    w = [info[k] for k in c if k in info]
    out = {"ds": ds, "heavy": heavy, "family": "heavy_grid", "cases": len(c), "dice": float(a.loc[c, "dice"].mean()), "default_dice": float(b.loc[c, "dice"].mean()),
           "delta": float(x.mean()), "ci": [lo, hi], "p_noninferior": p, "H1_unadjusted": bool(p < 0.025),
           "passes": float(np.mean([v["saved_passes"] for v in w])), "default_passes": float(np.mean([v["default_passes"] for v in w])),
           "windows": float(np.mean([v["saved_k"] for v in w]))}
    write_json(d / "report.json", out)
    log(f"grid12 report {ds}/{heavy}: {out['dice']:.4f} vs heavy {out['default_dice']:.4f}, delta {out['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], p {p:.3f}, "
        f"{out['passes']:.1f} vs {out['default_passes']:.0f} passes")
    return out


def pairs(datasets=None):
    out = []
    for ds in datasets or ["brats", "amos", "kits", "pancreas", "totalseg", "liver"]:
        for heavy in T.load(ds).triage.heavies:
            if declined12(ds, heavy):
                out.append((ds, heavy))
    return out


def run_all(datasets=None, log=print):
    for ds, heavy in pairs(datasets):
        if not (d13(ds, heavy) / "select.json").exists():
            raise RuntimeError(f"grid12 {ds}/{heavy}: run triage.fit13 fit + select first")
        if not sel_path(ds, heavy).exists():
            select(ds, heavy, log)
        if not lock_path(ds, heavy).exists():
            lock(ds, heavy, log)
        pred = C.paths(ds)["results"] / tag(heavy)
        if not (pred / "DONE.json").exists():
            test(ds, heavy, log=log)
        subprocess.run([str(C.ROOT / "envs" / "scout" / "bin" / "scout"), "evaluate", "--ds", ds, "--tags", tag(heavy)], check=True, cwd=str(C.ROOT))
        report(ds, heavy, log)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "all":
        run_all(sys.argv[2:] or None)
    else:
        {"select": select, "lock": lock, "test": test, "report": report}[what](sys.argv[2], sys.argv[3])
