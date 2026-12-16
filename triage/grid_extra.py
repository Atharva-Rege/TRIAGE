"""Post hoc test-set analyses at the heavy-grid point, for the pairs whose operating point comes from the heavy-grid family (triage/grid12.py:
KiTS23 and Pancreas U-Mamba, Liver nnU-Net), so that every table row has numbers for every pair (TRIAGE does not decline
anywhere). The operating point is the locked one (grid12.check); nothing here selects or changes it. Same analyses as the free-placed pairs:
  robust   scout-miss audit (triage.robust.case_job on the grid windows; CPU)
  ablate   kappa in {0, kappa*, inf} x beta in {beta*, 0} at the locked lambda, same windows (fit13 rows, lam_floor = lambda*)
  stress   confident whole-structure erasure (test_blind_f1_v12 injections, shared with the other heavy) at the locked point, then the
           crop cascade (no mirroring) on the same erasures (triage.crop.stress)
  match    routers entropy / roi / lc / fg / random on the heavy-grid windows with TRIAGE's own k and m per volume (v13.match13_case)
  python -m triage.grid_extra <step> <ds> <heavy> [router] | all [gpu]
The grid family has no taper; FOOT is used only to draw each window's footprint (acc > 0) in the audits, which then equals the window box.
"""
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scout import config as C
from scout.io import read_jsonl, write_json
from scout.timing import write_done
from triage.fit13 import d13, launch, spec13
from triage.grid12 import check, pairs, tag
from triage.knobs import knob_tag
from triage.test import roi_job, uniq

ROUTERS = ("entropy", "roi", "lc", "fg", "random")
STRESS = "test_blind_f1_v12"
FOOT = 0.5


def gdir(ds, h):
    return d13(ds, h, "test12g")


def evaluate(ds, t):
    subprocess.run([str(C.ROOT / "envs" / "scout" / "bin" / "scout"), "evaluate", "--ds", ds, "--tags", t], check=True, cwd=str(C.ROOT))


def ablate(ds, h, gpu=None, log=print):
    _, sel = check(ds, h)
    d = gdir(ds, h)
    cfg, hh, ids, spec = spec13(ds, h, "test", "fit13", d / "ablation_rows.jsonl")
    lam = float(sel["lam"])
    spec.update(lambdas=[lam], lam_floor=lam, kappas=uniq([0.0, float(sel["kappa"]), 1e9]), betas=uniq([float(sel["beta"]), 0.0]))
    sp = d / "ablation_spec.json"
    sp.write_text(json.dumps(spec))
    log(f"grid_extra ablate {ds}/{h}: {len(ids)} test cases, lambda {lam:g}, kappas {spec['kappas']}, betas {spec['betas']}")
    launch(ds, h, cfg, hh, sp, gpu, log)
    rows = [r for r in read_jsonl(d / "ablation_rows.jsonl") if r["kappa"] == float(sel["kappa"]) and r["beta"] == float(sel["beta"])]
    log(f"grid_extra ablate {ds}/{h}: locked setting reproduces Dice {np.mean([r['mean_dice'] for r in rows]):.4f}, {np.mean([r['passes'] for r in rows]):.1f} passes")


def match(ds, h, router, gpu=None, log=print):
    _, sel = check(ds, h)
    d = gdir(ds, h)
    wins = {w["case"]: w for w in read_jsonl(d / "test_rows_windows.jsonl")}
    t = f"{tag(h)}_{router}"
    pred = C.paths(ds)["results"] / t / "predictions"
    cfg, hh, ids, spec = spec13(ds, h, "test", "match13", d / f"match_{router}.jsonl")
    if not all(c in wins for c in ids):
        raise RuntimeError(f"grid_extra match {ds}/{h}: the grid test run is incomplete")
    boxes = {}
    if router == "roi":
        with ProcessPoolExecutor(int(cfg.triage.sim.workers)) as ex:
            boxes = dict(ex.map(roi_job, [(ds, c, float(cfg.triage.sim.roi_margin_mm)) for c in ids]))
    spec.update(router=router, beta=float(sel["beta"]), save_dir=str(pred),
                cases=[{**c, "roi": boxes.get(c["case"]), "match": {"k": wins[c["case"]]["saved_k"], "m": wins[c["case"]]["saved_mirrored"]}} for c in spec["cases"]])
    sp = d / f"match_{router}_spec.json"
    sp.write_text(json.dumps(spec))
    log(f"grid_extra match {ds}/{h}/{router}: {len(ids)} test cases")
    launch(ds, h, cfg, hh, sp, gpu, log)
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": t, "router": router, "selected": sel}, extra={"tag": t, "cases": ids})
    evaluate(ds, t)
    rows = read_jsonl(d / f"match_{router}_windows.jsonl")
    log(f"grid_extra match {ds}/{h}/{router}: Dice (in worker) {np.mean([r['saved_dice'] for r in rows]):.4f}, {np.mean([r['saved_passes'] for r in rows]):.1f} passes")


def stress(ds, h, gpu=None, log=print):
    from triage.crop import stress as crop_stress
    from triage.robust import plans_for, props_for
    from triage.stress import strata_job, stress_dir

    _, sel = check(ds, h)
    sd = stress_dir(ds, STRESS)
    inj = json.loads((sd / "injections.json").read_text())
    d = gdir(ds, h)
    out = d / "stress_rows.jsonl"
    cfg, hh, ids, spec = spec13(ds, h, "test", "fit13", out)
    lam = float(sel["lam"])
    cases = [dict(c, light=inj[c["case"]]["light"]) for c in spec["cases"] if inj.get(c["case"], {}).get("injections")]
    spec.update(lambdas=[1e30, lam], lam_floor=lam, kappas=[float(sel["kappa"])], betas=[float(sel["beta"])], cases=cases)
    sp = d / "stress_spec.json"
    sp.write_text(json.dumps(spec))
    log(f"grid_extra stress {ds}/{h}: {len(cases)} test cases with erased structures")
    launch(ds, h, cfg, hh, sp, gpu, log)
    rows = {(r["case"], r["lam_i"]): r for r in read_jsonl(out)}
    wins = {w["case"]: w for w in read_jsonl(out.with_name(out.stem + "_windows.jsonl"))}
    geo, plans = props_for(ds, h), plans_for(ds, h)
    hp = lambda cid: str(C.paths(ds)["results"] / knob_tag(h, "tta1_s0.5") / "predictions" / f"{cid}.nii.gz")
    jobs = [(ds, h, c["case"], inj[c["case"]]["injections"], wins[c["case"]]["starts"], FOOT, hp(c["case"]), (geo[c["case"]], plans)) for c in cases]
    with ProcessPoolExecutor(16) as ex:
        strata = [x for r in ex.map(strata_job, jobs) for x in r]
    res = []
    for s in strata:
        i = s["cls"] if ds == "brats" else s["cls"] - 1
        res.append({**s, "scout": rows[(s["case"], 0)]["dice"][i], "v1": rows[(s["case"], 1)]["dice"][i]})
    write_json(sd / f"{h}_stress_{STRESS}_none_strata.json", res)
    summ = {"ds": ds, "heavy": h, "split": "test", "frac": 1.0, "variant": "none", "point": "grid", "strata": {}}
    for st in ("adjacent", "far", "inside"):
        r = [x for x in res if x["stratum"] == st]
        if r:
            m = {k: float(np.mean([x[k] for x in r])) for k in ("scout", "v1", "heavy_dice")}
            gap = m["heavy_dice"] - m["scout"]
            summ["strata"][st] = {**m, "n": len(r), "recovery_v1": (m["v1"] - m["scout"]) / gap if gap > 1e-9 else None}
    write_json(sd / f"{h}_none_summary.json", summ)
    m = {k: float(np.mean([x[k] for x in res])) for k in ("scout", "v1", "heavy_dice")}
    log(f"grid_extra stress {ds}/{h}: {len(res)} erased structures ({sum(x['stratum'] == 'far' for x in res)} outside every window), class Dice scout "
        f"{m['scout']:.3f} TRIAGE {m['v1']:.3f} heavy {m['heavy_dice']:.3f}, recovery {(m['v1'] - m['scout']) / max(m['heavy_dice'] - m['scout'], 1e-9):.2f}")
    crop_stress(ds, h, 0, STRESS, gpu, log)


def robust(ds, h, workers=16, log=print):
    from triage.robust import case_job, out_dir, plans_for, props_for, spec_for, summarize

    _, sel = check(ds, h)
    spec = spec_for(ds, h)
    wins = {w["case"]: w for w in read_jsonl(gdir(ds, h) / "test_rows_windows.jsonl")}
    locks = {h: {"lam": float(sel["lam"]), "taper": FOOT, "tag": tag(h), "version": "grid"}}
    geo = (props_for(ds, h, workers, log), plans_for(ds, h))
    jobs = [(ds, c["case"], c, {h: (geo[0][c["case"]], geo[1])}, spec["floors"], {h: wins[c["case"]]}, locks) for c in spec["cases"] if c["case"] in wins]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(case_job, jobs))
    write_json(out_dir(ds) / f"audit_test_grid_{h}.json", res)
    s = summarize(ds, res)
    write_json(out_dir(ds) / f"summary_test_grid_{h}.json", s)
    e = s["heavies"][h]
    log(f"grid_extra robust {ds}/{h}: outside median {100 * e['outside_median']:+.3f} max {100 * e['outside_max']:+.3f} pts, bound mean {100 * e['bound_mean']:.3f}, "
        f">0.5 pt {e['bound_over_0.5pt']}/{len(res)}, missed {e['missed_structures']} ({e['missed_covered_90']} in windows)")


def done(ds, h, step, router=None):
    d = gdir(ds, h)
    if step == "robust":
        from triage.robust import out_dir
        return (out_dir(ds) / f"summary_test_grid_{h}.json").exists()
    if step == "ablate":
        p = d / "ablation_rows_windows.jsonl"
        return p.exists() and len(read_jsonl(p)) == len(read_jsonl(d / "test_rows_windows.jsonl"))
    if step == "stress":
        return (d13(ds, h, f"crop_tta0_stress_{STRESS}") / "summary.json").exists()
    return (C.paths(ds)["results"] / f"{tag(h)}_{router}" / "metrics_summary.json").exists()


def run_all(gpu=None, log=print):
    P = pairs()
    plan = [("robust", None)] + [("ablate", None), ("stress", None)] + [("match", r) for r in ROUTERS]
    for step, r in plan:
        for ds, h in P:
            if done(ds, h, step, r):
                continue
            log(f"grid_extra: {step} {ds}/{h}" + (f"/{r}" if r else ""))
            if step == "robust":
                robust(ds, h, log=log)
            elif step == "match":
                match(ds, h, r, gpu, log)
            else:
                {"ablate": ablate, "stress": stress}[step](ds, h, gpu, log)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "all":
        run_all(int(a[1]) if len(a) > 1 else None)
    elif a[0] == "match":
        match(a[1], a[2], a[3])
    elif a[0] == "robust":
        robust(a[1], a[2])
    else:
        {"ablate": ablate, "stress": stress}[a[0]](a[1], a[2])
