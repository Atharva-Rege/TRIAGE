"""PLAN 4c.12 lost-lesion attribution (post hoc, test): where do the lesions lie that the heavy model detects and TRIAGE does not?

Lesions and detection as in triage/lesions.py (dilated reference components > 50 mm3, a hit is any predicted lesion voxel in the dilated
component). Window coverage as in triage/robust.py: outside (no voxel under a window), partly, rim (all under a window, not all in a core,
taper weight >= 0.5) and core.
  python -m triage.lesion_attr <ds> <heavy> <version: v12 | v13>
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage

from scout import config as C
from scout.io import load_nifti, read_jsonl, write_json
from triage import config as T
from triage.geometry import HeavyGeom
from triage.lesions import PAIRS, S26, SETS, VMIN
from triage.lock import lock_entry
from triage.robust import coverage, plans_for, props_for, spec_for


def windows(ds, heavy, version):
    root = T.paths(ds)["root"]
    if version == "v13":
        p, sel = root / "test13" / heavy / "test_rows_windows.jsonl", json.loads((root / "fit13" / heavy / "select.json").read_text())["selected"]
        return {r["case"]: r for r in read_jsonl(p)}, sel, f"triage_{heavy}_v13"
    p12 = root / "test12" / heavy / "test_rows_windows.jsonl"
    if p12.exists():
        sel = json.loads((root / "fit12" / heavy / "select.json").read_text())["selected"]
        return {r["case"]: r for r in read_jsonl(p12)}, sel, f"triage_{heavy}_v12"
    return {r["case"]: r for r in read_jsonl(root / "test" / heavy / "test_rows_windows.jsonl")}, lock_entry(ds, heavy)["selected"], \
        f"triage_{heavy}_risk_lamstar"


def case_job(args):
    ds, sc, pr, plans, w, taper, tags = args
    cid, meta = sc["case"], sc["meta"]
    shape = tuple(meta["native_shape"])
    gt = load_nifti(sc["gt"], dtype=np.uint8).data
    vox = float(np.prod(nib.load(sc["gt"]).header.get_zooms()[:3]))
    geom = HeavyGeom(meta["native_shape"], meta["perm"], meta["affine"], plans["reader"], pr["bbox"], pr["crop_shape"], pr["spacing"], plans["spacing"],
                     plans["patch"], plans.get("grid", "nnunet"))
    K = int(w.get("saved_k", len(w["starts"])))
    acc = coverage(geom, w["starts"][:K], taper, shape)
    cov, core = acc > 0, acc >= 0.5
    P = {k: np.asarray(load_nifti(str(C.paths(ds)["results"] / t / "predictions" / f"{cid}.nii.gz"), dtype=np.uint8).data) for k, t in tags.items()}
    out = []
    for name, labs in SETS[ds].items():
        G = np.isin(gt, labs)
        D = ndimage.binary_dilation(G, S26)
        groups, ng = ndimage.label(D, S26)
        for g in range(1, ng + 1):
            m = (groups == g) & G
            if m.sum() * vox <= VMIN:
                continue
            d = groups == g
            hit = {k: bool((np.isin(p, labs) & d).any()) for k, p in P.items()}
            out.append({"case": cid, "set": name, "vox": int(m.sum()), "cov": float(cov[m].mean()), "core": float(core[m].mean()), **hit})
    return out


def kind(r):
    return "outside" if r["cov"] == 0 else "partly" if r["cov"] < 1 else "rim" if r["core"] < 1 else "core"


def main(ds, heavy, version):
    spec = spec_for(ds, heavy)
    wins, sel, ttag = windows(ds, heavy, version)
    roles = PAIRS[ds][heavy]
    tags = {"S": roles["S"], "H": roles["H"], "T": ttag}
    pr, plans = props_for(ds, heavy), plans_for(ds, heavy)
    jobs = [(ds, c, pr[c["case"]], plans, wins[c["case"]], float(sel.get("taper", 0.5)), tags) for c in spec["cases"] if c["case"] in wins]
    with ProcessPoolExecutor(12) as ex:
        rows = [r for rs in ex.map(case_job, jobs) for r in rs]
    res = {"ds": ds, "heavy": heavy, "version": version, "tag": ttag, "sets": {}}
    for name in SETS[ds]:
        R = [r for r in rows if r["set"] == name]
        lost = [r for r in R if r["H"] and not r["T"]]
        rescued = [r for r in R if r["H"] and not r["S"] and r["T"]]
        missed = [r for r in R if r["H"] and not r["S"]]
        cnt = lambda xs: {k: sum(kind(r) == k for r in xs) for k in ("outside", "partly", "rim", "core")}
        res["sets"][name] = {"lesions": len(R), "heavy_found": sum(r["H"] for r in R), "triage_found": sum(r["T"] for r in R),
                             "scout_missed_heavy_found": len(missed), "rescued": len(rescued), "lost": len(lost),
                             "lost_where": cnt(lost), "missed_where": cnt(missed), "all_where": cnt(R),
                             "lost_median_vox": float(np.median([r["vox"] for r in lost])) if lost else None,
                             "all_median_vox": float(np.median([r["vox"] for r in R])) if R else None}
        s = res["sets"][name]
        print(f"{ds}/{heavy}/{version} {name}: {s['lesions']} lesions, heavy {s['heavy_found']}, TRIAGE {s['triage_found']}; scout-missed heavy-found "
              f"{s['scout_missed_heavy_found']}, rescued {s['rescued']}; lost {s['lost']} where {s['lost_where']} (median {s['lost_median_vox']} vox); "
              f"all lesions where {s['all_where']}")
    d = T.paths(ds)["root"] / "lesion"
    write_json(d / f"{heavy}_{version}_attr.json", res)
    (d / f"{heavy}_{version}_attr_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
