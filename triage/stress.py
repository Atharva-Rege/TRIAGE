import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from scout.data.index import load_index
from scout.data.preprocess import load_meta, load_pre
from scout.io import load_nifti, read_jsonl, write_json
from triage import config as T
from triage.audit2 import Score, case_geom, coverage
from triage.fit2 import v2_dir, v2cfg

NESTED = {0: (0, 1, 2), 1: (1, 2), 2: (2,)}


def inject(P, truth, ds, rng, per_case, frac, eps, blind=False):
    P = P.clone()
    out = []
    if ds == "brats":
        present = [r for r in range(3) if int(truth[r].sum()) >= 50]
    else:
        lab = truth
        present = [c for c in range(1, P.shape[0]) if int((lab == c).sum()) >= 50]
    if not present:
        return P, out
    pick = rng.choice(present, size=min(per_case, len(present)), replace=False)
    for c in sorted(int(v) for v in pick):
        m = truth[c] if ds == "brats" else truth == c
        idx = torch.nonzero(m)
        lo = idx.min(0).values.tolist()
        hi = (idx.max(0).values + 1).tolist()
        a = int(rng.integers(3))
        cut = lo[a] + max(1, int(round(frac * (hi[a] - lo[a]))))
        if rng.integers(2):
            lo[a] = hi[a] - (cut - lo[a])
        else:
            hi[a] = cut
        sl = tuple(slice(lo[k], hi[k]) for k in range(3))
        if ds == "brats":
            for r in NESTED[c]:
                P[r][sl] = eps
        else:
            o = P[(slice(None),) + sl].clone()
            if blind:
                o[0] = o[0] + torch.clamp(o[c] - eps, min=0.0)
                o[c] = torch.clamp(o[c], max=eps)
            else:
                o[c] = 0.0
                o[0] = torch.where(o.sum(0) < 1e-6, torch.ones_like(o[0]), o[0])
                o = o / o.sum(0, keepdim=True) * (1.0 - eps)
                o[c] = eps
            P[(slice(None),) + sl] = o
        out.append({"cls": c, "lo": lo, "hi": hi})
    return P, out


def stress_dir(ds, split):
    return T.paths(ds)["root"] / "stress" / split


def light_dir(ds, split):
    from scout import config as C

    return C.work_root() / "data" / "triage" / ds / "stress" / split


def make_job(args):
    ds, cid, light, seed, per_case, frac, eps, split, blind = args
    torch.set_num_threads(4)
    cfg = T.load(ds)
    P = torch.from_numpy(np.load(light).astype(np.float32))
    lab = np.asarray(load_pre(cfg, cid)[1])
    truth = torch.from_numpy(lab > 127) if ds == "brats" else torch.from_numpy(lab.argmax(0))
    rng = np.random.default_rng([int(seed), int.from_bytes(cid.encode()[-8:], "little")])
    Q, inj = inject(P, truth, ds, rng, int(per_case), float(frac), float(eps), bool(blind))
    out = light_dir(ds, split) / f"{cid}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, Q.numpy().astype(np.float16))
    return cid, str(out), inj


def make_stress(ds, cases, split, log=print, frac=None, blind=False):
    s = v2cfg().stress
    f = float(s.block_frac) if frac is None else float(frac)
    jobs = [(ds, c["case"], c["light"], int(s.seed), int(s.per_case), f, float(s.confident_bg), split, bool(blind)) for c in cases]
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(make_job, jobs))
    inj = {cid: {"light": p, "injections": i} for cid, p, i in res}
    d = stress_dir(ds, split)
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "injections.json", inj)
    log(f"stress {ds}/{split}: {sum(len(v['injections']) for v in inj.values())} injected blind misses in {len(inj)} scans (seed {int(s.seed)})")
    return inj


def strata_job(args):
    ds, heavy, cid, inj, starts, taper, heavy_pred, test_geom = args
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    meta = load_meta(cfg, cid)
    gt = load_nifti(idx["cases"][cid]["label"], dtype=np.uint8).data
    if test_geom is None:
        geom = case_geom(ds, cid, meta)
    else:
        from triage.geometry import HeavyGeom

        pr, plans = test_geom
        geom = HeavyGeom(meta["native_shape"], meta["perm"], meta["affine"], plans["reader"], pr["bbox"], pr["crop_shape"], pr["spacing"], plans["spacing"],
                         plans["patch"])
    acc = coverage(geom, starts, taper, gt.shape)
    k = 4 if ds == "brats" else len(idx["classes"])
    S = Score(ds, gt, k)
    H = load_nifti(heavy_pred, dtype=np.uint8).data
    dh = S.dice(S.cm(H)).tolist()
    out = []
    for x in inj:
        c = int(x["cls"])
        m = [gt > 0, (gt == 1) | (gt == 3), gt == 3][c] if ds == "brats" else gt == c
        inside, outside = bool((m & (acc > 0)).any()), bool((m & (acc <= 0)).any())
        stratum = "adjacent" if inside and outside else ("inside" if inside else "far")
        out.append({"case": cid, "cls": c, "stratum": stratum, "heavy_dice": dh[c if ds == "brats" else c - 1]})
    return out


def run_strata(ds, heavy, tag, split, v1_name="v1", log=print, test=False):
    d = v2_dir(ds, heavy)
    geo, plans = None, None
    if test:
        from triage.robust import plans_for, props

        geo, plans = props(ds), plans_for(ds)
    inj = json.loads((stress_dir(ds, split) / "injections.json").read_text())
    wins = {}
    for w in read_jsonl(d / f"{tag}_rows_windows.jsonl"):
        if w["risk"] == "r":
            wins[w["case"]] = w
    rows = read_jsonl(d / f"{tag}_rows.jsonl")
    k0 = {r["case"]: (r["k0"], r["taper"]) for r in rows if r["variant"] == v1_name}
    cfg = T.load(ds)
    jobs = []
    for cid, v in inj.items():
        if cid not in wins or cid not in k0:
            continue
        K0, taper = k0[cid]
        if test:
            from scout import config as C
            from triage.knobs import knob_tag

            hp = str(C.paths(ds)["results"] / knob_tag(heavy, "tta1_s0.5") / "predictions" / f"{cid}.nii.gz")
            jobs.append((ds, heavy, cid, v["injections"], wins[cid]["starts"][:K0], taper, hp, (geo[cid], plans)))
        else:
            jobs.append((ds, heavy, cid, v["injections"], wins[cid]["starts"][:K0], taper, str(T.heavy_val_dir(ds, heavy, cfg) / f"{cid}.nii.gz"), None))
    with ProcessPoolExecutor(16) as ex:
        strata = [x for r in ex.map(strata_job, jobs) for x in r]
    by = {}
    for r in rows:
        by.setdefault(r["case"], {})[r["variant"]] = r
    out = []
    for s in strata:
        e = dict(s)
        for var, r in by.get(s["case"], {}).items():
            i = s["cls"] if ds == "brats" else s["cls"] - 1
            e[var] = r["dice"][i]
        out.append(e)
    write_json(stress_dir(ds, split) / f"{heavy}_{tag}_strata.json", out)
    return out
