import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scout import config as C
from scout.io import read_jsonl, write_json
from scout.timing import write_done
from triage import config as T
from triage.fit13 import d13, launch, spec13
from triage.knobs import knob_tag
from triage.test import bootstrap, case_dice, roi_job


def tag(heavy, tta):
    return f"{heavy}_roicrop_tta{int(tta)}"


def run(ds, heavy, tta, split="test", gpu=None, log=print):
    tta = int(tta)
    d = d13(ds, heavy, f"crop_tta{tta}")
    pred = C.paths(ds)["results"] / tag(heavy, tta) / "predictions"
    cfg, h, ids, spec = spec13(ds, heavy, split, "crop13", d / "rows.jsonl", {"tta": tta, "dir": str(pred)})
    with ProcessPoolExecutor(int(cfg.triage.sim.workers)) as ex:
        boxes = dict(ex.map(roi_job, [(ds, c, float(cfg.triage.sim.roi_margin_mm)) for c in ids]))
    for c in spec["cases"]:
        c["roi"] = boxes[c["case"]]
    sp = d / "spec.json"
    sp.write_text(json.dumps(spec))
    log(f"crop {ds}/{heavy}: {len(ids)} {split} cases, scout box + {float(cfg.triage.sim.roi_margin_mm):g} mm, heavy grid on the crop, tta {tta}")
    launch(ds, heavy, cfg, h, sp, gpu, log)
    if all((pred / f"{c}.nii.gz").exists() for c in ids):
        write_done(pred.parent, {"tag": tag(heavy, tta), "baseline": "scout-ROI crop cascade (PLAN 4c.9 S3)"}, extra={"tag": tag(heavy, tta), "cases": ids})


def report(ds, heavy, tta, log=print):
    tta = int(tta)
    cfg = T.load(ds)
    d = d13(ds, heavy, f"crop_tta{tta}")
    info = read_jsonl(d / "rows_windows.jsonl")
    a, b = case_dice(ds, tag(heavy, tta)), case_dice(ds, knob_tag(heavy, "tta1_s0.5"))
    c = a.index.intersection(b.index)
    x = (a.loc[c, "dice"] - b.loc[c, "dice"]).to_numpy()
    t = cfg.triage.test
    lo, hi, p = bootstrap(x, int(t.bootstrap), int(t.seed), float(t.margin))
    out = {"ds": ds, "heavy": heavy, "tta": tta, "cases": len(c), "dice": float(a.loc[c, "dice"].mean()), "default_dice": float(b.loc[c, "dice"].mean()),
           "delta": float(x.mean()), "ci": [lo, hi], "p_noninferior": p, "passes": float(np.mean([w["saved_passes"] for w in info])),
           "default_passes": float(np.mean([w["default_passes"] for w in info])), "windows": float(np.mean([w["saved_k"] for w in info]))}
    write_json(d / "report.json", out)
    log(f"crop {ds}/{heavy} tta {tta}: {out['dice']:.4f} vs heavy {out['default_dice']:.4f}, delta {out['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
        f"{out['passes']:.1f} vs {out['default_passes']:.0f} passes")
    return out


def stress_roi_job(args):
    import torch

    from scout.data.preprocess import load_meta
    from triage.sim import light_native, roi_box

    ds, cid, light, margin = args
    torch.set_num_threads(4)
    meta = load_meta(T.load(ds), cid)
    return cid, roi_box(light_native(torch.from_numpy(np.load(light).astype(np.float32)), meta, ds), meta, margin)


def stress_score_job(args):
    from scout.data.index import load_index
    from scout.io import load_nifti
    from triage.audit2 import Score

    ds, cid, pred, inj = args
    idx = load_index(ds, T.load(ds))
    gt = load_nifti(idx["cases"][cid]["label"], dtype=np.uint8).data
    S = Score(ds, gt, 4 if ds == "brats" else len(idx["classes"]))
    d = S.dice(S.cm(load_nifti(pred, dtype=np.uint8).data))
    return [(cid, int(x["cls"]), float(d[int(x["cls"]) if ds == "brats" else int(x["cls"]) - 1])) for x in inj]


def stress(ds, heavy, tta, name="test_blind_f1", gpu=None, log=print):
    """Crop cascade under the scout-miss stress test: box and outside fill come from the erased scout posterior, with the same
    injections that TRIAGE's stress run used (results/triage/<ds>/stress/<name>)."""
    from triage.stress import stress_dir

    tta = int(tta)
    sd = stress_dir(ds, name)
    inj = json.loads((sd / "injections.json").read_text())
    d = d13(ds, heavy, f"crop_tta{tta}_stress_{name}")
    pred = d / "pred"
    cfg, h, ids, spec = spec13(ds, heavy, "test", "crop13", d / "rows.jsonl", {"tta": tta, "dir": str(pred)})
    spec["cases"] = [dict(c, light=inj[c["case"]]["light"]) for c in spec["cases"] if c["case"] in inj]
    margin = float(cfg.triage.sim.roi_margin_mm)
    with ProcessPoolExecutor(int(cfg.triage.sim.workers)) as ex:
        boxes = dict(ex.map(stress_roi_job, [(ds, c["case"], c["light"], margin) for c in spec["cases"]]))
    todo = [dict(c, roi=boxes[c["case"]]) for c in spec["cases"] if not (pred / f"{c['case']}.nii.gz").exists()]
    if todo:
        sp = d / "spec.json"
        sp.write_text(json.dumps({**spec, "cases": todo}))
        log(f"crop stress {ds}/{heavy}/{name}: {len(todo)} cases, box from the erased scout + {margin:g} mm, tta {tta}")
        launch(ds, heavy, cfg, h, sp, gpu, log)
    jobs = [(ds, c["case"], str(pred / f"{c['case']}.nii.gz"), inj[c["case"]]["injections"]) for c in spec["cases"] if inj[c["case"]]["injections"]]
    with ProcessPoolExecutor(16) as ex:
        crop = {(cid, k): v for r in ex.map(stress_score_job, jobs) for cid, k, v in r}
    rows = []
    for f in sorted(sd.glob(f"{heavy}_*_strata.json")):
        rows = [dict(x, crop=crop[(x["case"], int(x["cls"]))]) for x in json.loads(f.read_text()) if (x["case"], int(x["cls"])) in crop]
        break
    keys = ("scout", "v1", "heavy_dice", "crop")
    info = [w for w in read_jsonl(d / "rows_windows.jsonl") if "saved_passes" in w] if (d / "rows_windows.jsonl").exists() else []
    out = {"ds": ds, "heavy": heavy, "tta": tta, "stress": name, "n": len(rows), "passes": float(np.mean([w["saved_passes"] for w in info])) if info else None,
           "strata": {}}
    for st in ("all", "inside", "adjacent", "far"):
        r = [x for x in rows if st == "all" or x["stratum"] == st]
        if not r:
            continue
        m = {k: float(np.mean([x[k] for x in r])) for k in keys}
        gap = m["heavy_dice"] - m["scout"]
        m.update(n=len(r), recovery_triage=(m["v1"] - m["scout"]) / gap if gap > 1e-9 else None,
                 recovery_crop=(m["crop"] - m["scout"]) / gap if gap > 1e-9 else None)
        out["strata"][st] = m
        log(f"crop stress {ds}/{heavy}/{name} {st:8s}: {len(r)} erased structures, Dice scout {m['scout']:.3f} TRIAGE {m['v1']:.3f} "
            f"crop {m['crop']:.3f} heavy {m['heavy_dice']:.3f}")
    write_json(d / "summary.json", out)
    return out


if __name__ == "__main__":
    {"run": run, "report": report, "stress": stress}[sys.argv[1]](*sys.argv[2:])
