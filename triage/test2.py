import hashlib
import json
import time

import numpy as np

from scout import config as C
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from scout.timing import write_done
from triage import config as T
from triage.fit2 import miss_dir, run_fit2, v2_dir, v2cfg
from triage.knobs import knob_tag
from triage.lock import code_sha, lock_path, sha
from triage.test import bootstrap, case_dice, holm, test_dir

DATASETS = ("brats", "amos")


def lock_v2_path():
    return C.work_root() / "results" / "triage" / "lock_v2.json"


def plan_7b_sha():
    text = (C.ROOT / "PLAN.md").read_text()
    return hashlib.sha256(text[text.index("## 7b. "):text.index("## 8. ")].encode()).hexdigest()


def v2_tag(heavy, safe=False):
    return f"triage_{heavy}_{'v2safe' if safe else 'v2'}_lamstar"


def pair_entry(ds, heavy, variant):
    d = v2_dir(ds, heavy)
    sel = json.loads((d / "val_select.json").read_text())["variants"][variant]["selected"]
    if sel is None:
        raise RuntimeError(f"lock v2 {ds}/{heavy}: variant {variant} selected nothing")
    var = {"name": variant, **dict(v2cfg().variants[variant])}
    lams = json.loads((d / "lambdas_val.json").read_text())[var["risk"]][str(float(sel["taper"]))]
    if abs(lams[int(sel["lam_i"])] - sel["lam"]) > 1e-12:
        raise RuntimeError(f"lock v2 {ds}/{heavy}: lambda index mismatch")
    keep = ("taper", "kappa", "beta", "lam", "lam_i", "dice", "delta", "delta_lo", "passes", "windows", "followups", "tail", "tail_loss")
    return {"variant": variant, "definition": var, "selected": {k: sel[k] for k in keep}, "lambdas": lams,
            "select_sha256": sha(d / "val_select.json"),
            "rows_sha256": {t: sha(d / f"{t}_rows.jsonl") for t in ("val", "val_r", "val_m1", "val_extra") if (d / f"{t}_rows.jsonl").exists()}}


def lock_v2(choice, force=False, log=print):
    out = lock_v2_path()
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; the v2 lock is written once")
    v1 = json.loads(lock_path().read_text())
    if sha(C.CONFIG_DIR / "triage.yaml") != v1["config_sha256"]:
        raise RuntimeError("v1 lock no longer verifies: configs/triage.yaml changed")
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "config_sha256": sha(C.CONFIG_DIR / "triage_v2.yaml"), "plan_7b_sha256": plan_7b_sha(),
           "code_sha256": code_sha(), "v1_lock_created": v1["created"],
           "tables": {ds: sha(miss_dir(ds) / "table.pt") for ds in DATASETS if (miss_dir(ds) / "table.pt").exists()},
           "pairs": {ds: {h: pair_entry(ds, h, choice[ds][h]) for h in choice[ds]} for ds in choice}}
    write_json(out, rec)
    for ds, per in rec["pairs"].items():
        for h, e in per.items():
            s = e["selected"]
            log(f"lock v2 {ds}/{h}: {e['variant']} tau {s['taper']} kappa {s['kappa']:g} beta {s['beta']:g} lambda* {s['lam']:.4g} "
                f"(val delta {s['delta']:+.4f}, {s['passes']:.1f} passes)")
    log(f"v2 lock written to {out}")
    return rec


def check_lock_v2(ds, heavy):
    rec = json.loads(lock_v2_path().read_text())
    e = rec["pairs"][ds][heavy]
    bad = []
    if sha(C.CONFIG_DIR / "triage_v2.yaml") != rec["config_sha256"]:
        bad.append("configs/triage_v2.yaml")
    if plan_7b_sha() != rec["plan_7b_sha256"]:
        bad.append("PLAN.md section 7b")
    if ds in rec["tables"] and sha(miss_dir(ds) / "table.pt") != rec["tables"][ds]:
        bad.append(f"miss table {ds}")
    if sha(v2_dir(ds, heavy) / "val_select.json") != e["select_sha256"]:
        bad.append(f"v2 fit {ds}/{heavy}")
    if bad:
        raise RuntimeError(f"v2 lock check failed, changed since the lock: {', '.join(bad)}")
    return rec, e


def run_test2(ds, heavy, gpu=None, log=print):
    rec, e = check_lock_v2(ds, heavy)
    s = e["selected"]
    name = e["variant"]
    cfg = T.load(ds)
    ids = load_splits(ds, cfg)["test"]
    cases = json.loads((test_dir(ds, heavy) / "test_spec.json").read_text())["cases"]
    pred = C.paths(ds)["results"] / v2_tag(heavy) / "predictions"
    pt = {"tapers": [float(s["taper"])], "kappas": [float(s["kappa"])], "betas": [float(s["beta"])]}
    save = [{"variant": name, "taper": float(s["taper"]), "lam_i": int(s["lam_i"]), "kappa": float(s["kappa"]), "beta": float(s["beta"]), "dir": str(pred)}]
    run_fit2(ds, heavy, [name], "test", gpu=gpu, extra={name: {**e["definition"], **pt}}, save=save, cases=cases, field_tag="test", log=log)
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": v2_tag(heavy), "lock_v2": rec["created"], "selected": s}, extra={"tag": v2_tag(heavy), "cases": ids})
        log(f"test v2 {ds}/{heavy}: all {len(ids)} predictions written to {pred}")


def tail(d, dh, pts):
    return np.maximum(0.0, dh - d - pts)


def p_lower(x, n, seed):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float((1 + np.sum(m >= 0)) / (n + 1))


def report2(ds, log=print):
    v = v2cfg()
    cfg = T.load(ds)
    t = cfg.triage.test
    margin = float(t.margin)
    rec = json.loads(lock_v2_path().read_text())
    out = {"ds": ds, "margin": margin, "heavies": {}}
    for heavy in cfg.triage.heavies:
        v2 = case_dice(ds, v2_tag(heavy))
        v1 = case_dice(ds, f"triage_{heavy}_risk_lamstar")
        ref = case_dice(ds, knob_tag(heavy, str(t.default_setting)))
        if v2 is None or ref is None or v1 is None:
            log(f"report2 {ds}/{heavy}: waiting for metrics")
            continue
        cases = v2.index.intersection(ref.index).intersection(v1.index)
        d2, d1, dh = (x.loc[cases, "dice"].to_numpy() for x in (v2, v1, ref))
        lo, hi, p = bootstrap(d2 - dh, int(t.bootstrap), int(t.seed), margin)
        pts = float(v.gates.tail_points)
        tl1, tl2 = tail(d1, dh, pts), tail(d2, dh, pts)
        tlo, thi, tp = p_lower(tl2 - tl1, int(t.bootstrap), int(t.seed))
        rows = read_jsonl(v2_dir(ds, heavy) / "test_rows.jsonl")
        sel = rec["pairs"][ds][heavy]["selected"]
        at = [r for r in rows if r["lam_i"] == int(sel["lam_i"])]
        wins = {w["case"]: w for w in read_jsonl(test_dir(ds, heavy) / "test_rows_windows.jsonl")}
        default = float(np.mean([wins[c]["default_passes"] for c in wins]))
        passes = float(np.mean([r["passes"] for r in at]))
        e = {"cases": len(cases), "dice": float(d2.mean()), "v1_dice": float(d1.mean()), "default_dice": float(dh.mean()), "delta": float((d2 - dh).mean()),
             "ci": [lo, hi], "p_noninferior": p, "passes": passes, "followups": float(np.mean([r["followups"] for r in at])), "default_passes": default,
             "v1_passes": float(np.mean([wins[c]["saved_passes"] for c in wins])), "reduction": default / max(passes, 1e-9),
             "tail_v1": float(tl1.mean()), "tail_v2": float(tl2.mean()), "tail_ci": [tlo, thi], "p_tail": tp,
             "scans_1pt_v1": int((d1 - dh < -pts).sum()), "scans_1pt_v2": int((d2 - dh < -pts).sum())}
        e["H6"] = {"pass": e["reduction"] >= float(cfg.triage.gates.h2_min_reduction)}
        out["heavies"][heavy] = e
    hs = list(out["heavies"])
    for h, a in zip(hs, holm([out["heavies"][h]["p_noninferior"] for h in hs])):
        out["heavies"][h]["H5"] = {"p_holm": a, "pass": a < 0.025}
    for h, a in zip(hs, holm([out["heavies"][h]["p_tail"] for h in hs])):
        out["heavies"][h]["H7"] = {"p_holm": a, "pass": a < 0.025}
    write_json(T.paths(ds)["root"] / "test" / "report_v2.json", out)
    for h, e in out["heavies"].items():
        log(f"report2 {ds}/{h}: v2 {e['dice']:.4f} (v1 {e['v1_dice']:.4f}) vs default {e['default_dice']:.4f}, delta {e['delta']:+.4f} [{e['ci'][0]:+.4f}, {e['ci'][1]:+.4f}] "
            f"H5 {'PASS' if e['H5']['pass'] else 'FAIL'}; passes {e['passes']:.1f} (v1 {e['v1_passes']:.1f}, default {e['default_passes']:.0f}, H6 "
            f"{'PASS' if e['H6']['pass'] else 'FAIL'}); tail loss v1 {e['tail_v1']*100:.3f} v2 {e['tail_v2']*100:.3f} pts, H7 {'PASS' if e['H7']['pass'] else 'FAIL'} "
            f"(p {e['H7']['p_holm']:.3g}); scans >1pt below heavy v1 {e['scans_1pt_v1']} v2 {e['scans_1pt_v2']}")
    return out
