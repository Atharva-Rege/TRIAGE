import hashlib
import json
import time

from scout import config as C
from scout.io import write_json
from triage import config as T
from triage.fit import fit_dir

DATASETS = ("brats", "amos")
ORIGINAL_HEAVIES = ("nnunet_3d_fullres", "umamba_bot")


def original(ds, heavy):
    return ds is None or (ds in DATASETS and heavy in (None,) + ORIGINAL_HEAVIES)


def lock_path(ds=None, heavy=None):
    if original(ds, heavy):
        return C.work_root() / "results" / "triage" / "lock.json"
    return C.work_root() / "results" / "triage" / "locks" / f"{ds}_{heavy}.json"


def lock_entry(ds, heavy):
    rec = json.loads(lock_path(ds, heavy).read_text())
    return rec["pairs"][ds][heavy]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_gates_sha():
    text = (C.ROOT / "PLAN.md").read_text()
    a = text.index("## 7. Gates")
    return hashlib.sha256(text[a:text.index("\n## ", a) + 1].encode()).hexdigest()


def code_sha():
    h = hashlib.sha256()
    for p in sorted((C.ROOT / "triage").rglob("*.py")):
        h.update(str(p.relative_to(C.ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def pair_entry(ds, heavy):
    d = fit_dir(ds, heavy)
    fit = json.loads((d / "fit.json").read_text())
    sel = fit["selected"]
    if sel is None:
        raise RuntimeError(f"lock {ds}/{heavy}: the fit selected no setting")
    lams = json.loads((d / "fit_spec.json").read_text())["lambdas"][str(sel["taper"])]
    if abs(lams[int(sel["lam_i"])] - sel["lam"]) > 1e-12:
        raise RuntimeError(f"lock {ds}/{heavy}: lambda index {sel['lam_i']} does not match lambda* {sel['lam']}")
    keep = ("taper", "kappa", "beta", "lam", "lam_i", "dice", "delta", "delta_lo", "passes", "windows")
    return {"selected": {k: sel[k] for k in keep}, "lambdas": lams, "val_default_passes": fit["default_passes"], "val_D_H": fit["D_H"],
            "rule": fit["rule"], "fit_sha256": sha(d / "fit.json"), "fit_rows_sha256": sha(d / "fit_rows.jsonl")}


def lock(force=False, log=print, ds=None, heavy=None):
    if (ds is None) != (heavy is None) or (ds is not None and original(ds, heavy)):
        raise ValueError("lock takes no pair (the original four) or --ds and --heavy of a later dataset")
    out = lock_path(ds, heavy)
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; the lock is written once (use --force only to redo it before any test run)")
    cfg = T.load("brats")
    pairs = {d: {h: pair_entry(d, h) for h in ORIGINAL_HEAVIES} for d in DATASETS} if ds is None else {ds: {heavy: pair_entry(ds, heavy)}}
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "config_sha256": sha(C.CONFIG_DIR / "triage.yaml"), "plan_gates_sha256": plan_gates_sha(),
           "code_sha256": code_sha(), "test": dict(cfg.triage.test), "pairs": pairs}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, rec)
    for ds, per in rec["pairs"].items():
        for h, e in per.items():
            s = e["selected"]
            log(f"lock {ds}/{h}: tau {s['taper']} kappa {s['kappa']:g} beta {s['beta']:g} lambda* {s['lam']:.4g} (index {s['lam_i']} of {len(e['lambdas'])})")
    log(f"lock written to {out}")
    return rec


def check_lock(ds, heavy, log=print):
    p = lock_path(ds, heavy)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m triage.cli lock` after the fits and before any test run")
    rec = json.loads(p.read_text())
    e = rec["pairs"][ds][heavy]
    bad = []
    if sha(C.CONFIG_DIR / "triage.yaml") != rec["config_sha256"]:
        bad.append("configs/triage.yaml")
    if sha(fit_dir(ds, heavy) / "fit.json") != e["fit_sha256"]:
        bad.append(f"fit {ds}/{heavy}")
    if plan_gates_sha() != rec["plan_gates_sha256"]:
        bad.append("PLAN.md section 7")
    if bad:
        raise RuntimeError(f"lock check failed, changed since the lock: {', '.join(bad)}")
    if code_sha() != rec["code_sha256"]:
        log(f"test {ds}/{heavy}: WARNING triage code changed since the lock ({rec['created']})")
    return rec, e
