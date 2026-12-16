import argparse
import json
import sys
import time


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def lock_point(ds, heavy):
    from triage.lock import lock_entry

    return lock_entry(ds, heavy)["selected"]


def selected_point(ds, heavy, variant):
    from triage.fit2 import v2_dir

    if variant == "v1":
        return lock_point(ds, heavy)
    return json.loads((v2_dir(ds, heavy) / "val_select.json").read_text())["variants"][variant]["selected"]


def replay(ds, heavy, gpu, variant="v1"):
    from triage.fit2 import run_fit2, v2_dir

    s = selected_point(ds, heavy, variant)
    pt = {"tapers": [float(s["taper"])], "kappas": [float(s["kappa"])], "betas": [float(s["beta"])], "lam_i": [int(s["lam_i"])]}
    save = [{"variant": variant, "taper": float(s["taper"]), "lam_i": int(s["lam_i"]), "kappa": float(s["kappa"]), "beta": float(s["beta"]),
             "dir": str(v2_dir(ds, heavy) / "pred" / ("v1_lock" if variant == "v1" else f"{variant}_sel"))}]
    run_fit2(ds, heavy, [variant], f"replay_{variant}", gpu=gpu, extra={variant: pt}, save=save, log=log)


def g7(log):
    from scout import config as C
    from scout.io import write_json
    from triage.fit2 import v2_dir, v2cfg
    from triage.stress import stress_dir

    g = v2cfg().gates.g7
    pairs = [(ds, h) for ds in ("brats", "amos") for h in ("nnunet_3d_fullres", "umamba_bot")]
    res = {}
    for ds, h in pairs:
        p = v2_dir(ds, h) / "val_select.json"
        if not p.exists():
            continue
        sel = json.loads(p.read_text())["variants"]
        b = sel["v1"]["selected"]
        a1 = v2_dir(ds, h) / "replay_v1_audit.json"
        out1 = json.loads(a1.read_text())["points"]["v1"]["outside"] if a1.exists() else None
        for var, e in sel.items():
            s = e["selected"]
            if var == "v1" or s is None:
                continue
            ap = v2_dir(ds, h) / f"replay_{var}_audit.json"
            out = json.loads(ap.read_text())["points"].get(var, {}).get("outside") if ap.exists() else None
            sp = stress_dir(ds, "val") / f"{h}_{var}_summary.json"
            r = {"delta": s["delta"], "v1_delta": b["delta"], "passes": s["passes"], "v1_passes": b["passes"], "tail": s["tail"], "v1_tail": b["tail"],
                 "ok_delta": s["delta"] >= b["delta"] - float(g.max_delta_drop), "ok_passes": s["passes"] <= float(g.max_pass_ratio) * b["passes"],
                 "ok_tail": s["tail"] <= b["tail"], "ok_outside": None if out is None or out1 is None else out <= out1 + 1e-9,
                 "ok_stress": json.loads(sp.read_text())["pass"] if sp.exists() else None}
            res.setdefault(var, {})[f"{ds}/{h}"] = r
    summary = {}
    for var, pr in res.items():
        checks = [r[k] for r in pr.values() for k in ("ok_delta", "ok_passes", "ok_tail", "ok_outside", "ok_stress")]
        state = "FAIL" if False in checks else "PASS" if len(pr) == len(pairs) and None not in checks else "OPEN"
        summary[var] = state
        bad = [f"{k}: {', '.join(n for n in ('ok_delta', 'ok_passes', 'ok_tail', 'ok_outside', 'ok_stress') if r[n] is False)}" for k, r in pr.items()
               if False in (r["ok_delta"], r["ok_passes"], r["ok_tail"], r["ok_outside"], r["ok_stress"])]
        log(f"G7 {var:12s}: {state} ({len(pr)} pairs){'; failed ' + '; '.join(bad) if bad else ''}")
    write_json(C.work_root() / "results" / "triage" / "g7.json", {"summary": summary, "pairs": res})
    return summary


PARTS = ["val", "val_r", "val_m1", "val_extra"]


def fit_all(ds, heavy, gpu, part="all", only=None):
    from triage.fit2 import run_fit2, select2, v2cfg

    v = v2cfg()
    names = [*v.main, *v.ablations]
    if part == "r":
        names = [n for n in names if v.variants[n].risk == "r"]
    elif part == "m1":
        names = [n for n in names if v.variants[n].risk != "r"]
    tag = "val" if part == "all" else f"val_{part}"
    if only:
        names, tag = list(only), "val_extra"
    extra = None
    if str(v.fit.get("grid", "full")) == "lock":
        s = lock_point(ds, heavy)
        extra = {n: {"tapers": [float(s["taper"])], "kappas": [float(s["kappa"])], "betas": [float(s["beta"])]} for n in names}
    run_fit2(ds, heavy, names, tag, gpu=gpu, extra=extra, log=log)
    select2(ds, heavy, "val", log, parts=PARTS)


def stress(ds, heavy, gpu, split="val", variant="v2", frac=None, blind=False, point="v1"):
    import numpy as np

    from scout.io import write_json
    from triage.fit2 import run_fit2, v1_spec, v2_dir, v2cfg
    from triage.stress import make_stress, run_strata, stress_dir

    d = v2_dir(ds, heavy)
    name = (f"{split}_blind" if blind else split) + ("" if frac is None else f"_f{float(frac):g}") + ("" if point == "v1" else f"_{point}")
    names = ["scout", "v1"] + ([] if variant == "none" else [variant])
    if split == "val":
        cases = v1_spec(ds, heavy)["cases"]
    else:
        from triage.test import test_dir

        cases = json.loads((test_dir(ds, heavy) / "test_spec.json").read_text())["cases"]
    inj = stress_dir(ds, name) / "injections.json"
    made = json.loads(inj.read_text()) if inj.exists() else make_stress(ds, cases, name, log, frac, blind)
    cases = [{**c, "light": made[c["case"]]["light"]} for c in cases]
    if point == "v12":
        from triage.fit2 import v1_spec
        from triage.test12 import check12

        s1 = check12(ds, heavy)[1]
        lp = d / "lambdas_val.json"
        if not lp.exists():  # risk-only grid: the v1 fit grid that v1.2's lam_i indexes
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(json.dumps({"r": v1_spec(ds, heavy)["lambdas"]}))
    else:
        s1 = lock_point(ds, heavy)
    pt = lambda s: {"tapers": [float(s["taper"])], "kappas": [float(s["kappa"])], "betas": [float(s["beta"])], "lam_i": [int(s["lam_i"])]}
    extra = {"scout": {"risk": "r", "rounds": 0, "unity": False, "follow": False, "tapers": [float(s1["taper"])], "kappas": [0.0], "betas": [float(s1["beta"])],
                       "lam_i": [0]},
             "v1": pt(s1)}
    if variant != "none":
        sel = json.loads((d / "val_select.json").read_text())["variants"][variant]["selected"]
        extra[variant] = {"name": variant, **dict(v2cfg().variants[variant]), **pt(sel)}
    tag = f"stress_{name}" if variant == "v2" else f"stress_{name}_{variant}"
    run_fit2(ds, heavy, names, tag, gpu=gpu, extra=extra, cases=cases, field_tag=tag, log=log)
    rows = run_strata(ds, heavy, tag, name, test=split == "test")
    out = {"ds": ds, "heavy": heavy, "split": split, "frac": frac, "variant": variant, "strata": {}}
    keys = ("scout", "v1") + (() if variant == "none" else (variant,))
    for st in ("adjacent", "far", "inside"):
        r = [x for x in rows if x["stratum"] == st and all(k in x for k in keys)]
        if not r:
            continue
        m = {k: float(np.mean([x[k] for x in r])) for k in keys + ("heavy_dice",)}
        gap = m["heavy_dice"] - m["scout"]
        m["n"] = len(r)
        m["recovery_v1"] = (m["v1"] - m["scout"]) / gap if gap > 1e-9 else None
        if variant != "none":
            m["recovery_v2"] = (m[variant] - m["scout"]) / gap if gap > 1e-9 else None
        out["strata"][st] = m
        log(f"E5 {ds}/{heavy}/{name} {st:8s}: {len(r)} injected misses, class Dice scout {m['scout']:.3f} v1 {m['v1']:.3f} heavy {m['heavy_dice']:.3f}; "
            f"recovery v1 {m['recovery_v1']}" + ("" if variant == "none" else f", {variant} {m[variant]:.3f} recovery {m['recovery_v2']}"))
    if variant != "none":
        a, f = out["strata"].get("adjacent"), out["strata"].get("far")
        out["pass"] = bool((a is None or (a["recovery_v2"] is not None and a["recovery_v2"] >= 0.5)) and (f is None or f[variant] >= f["scout"] - 1e-9))
        log(f"E5 {ds}/{heavy}/{name}: {'PASS' if out['pass'] else 'FAIL'}")
    write_json(stress_dir(ds, name) / (f"{heavy}_summary.json" if variant == "v2" else f"{heavy}_{variant}_summary.json"), out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="triage-v2")
    p.add_argument("--gpu-pick", default=None)
    p.add_argument("what", choices=["replay", "audit", "g5", "e4", "tables", "fit", "select", "stress", "g7", "lock2", "test2", "report2"])
    p.add_argument("--ds", required=True)
    p.add_argument("--heavy", default="nnunet_3d_fullres")
    p.add_argument("--split", default="oof")
    p.add_argument("--part", default="all", choices=["all", "r", "m1"])
    p.add_argument("--names", nargs="*", default=None)
    p.add_argument("--variant", default="v1")
    p.add_argument("--frac", type=float, default=None)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--point", default="v1", choices=["v1", "v12"])
    a = p.parse_args(argv)
    gpu = None if a.gpu_pick in (None, "auto") else int(a.gpu_pick)
    if a.what == "replay":
        replay(a.ds, a.heavy, gpu, a.variant)
    elif a.what == "audit":
        from triage.audit2 import run_val_audit

        run_val_audit(a.ds, a.heavy, f"replay_{a.variant}", [a.variant], log)
    elif a.what == "g7":
        g7(log)
    elif a.what == "lock2":
        from triage.test2 import lock_v2

        lock_v2({ds: {h: a.variant for h in ("nnunet_3d_fullres", "umamba_bot")} for ds in ("brats", "amos")}, log=log)
    elif a.what == "test2":
        from triage.test2 import run_test2

        run_test2(a.ds, a.heavy, gpu, log)
    elif a.what == "report2":
        from triage.test2 import report2

        report2(a.ds, log)
    elif a.what == "g5":
        from triage.audit2 import run_g5

        run_g5(a.ds, a.heavy, a.split, log)
    elif a.what == "e4":
        from triage.audit2 import run_e4

        run_e4(a.ds, log)
    elif a.what == "fit":
        fit_all(a.ds, a.heavy, gpu, a.part, a.names)
    elif a.what == "select":
        from triage.fit2 import select2

        select2(a.ds, a.heavy, "val", log, parts=PARTS)
    elif a.what == "stress":
        stress(a.ds, a.heavy, gpu, a.split, a.variant, a.frac, a.blind, a.point)
    elif a.what == "tables":
        from triage.fit2 import run_tables

        run_tables(a.ds, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
