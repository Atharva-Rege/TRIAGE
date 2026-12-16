import json

import numpy as np

from scout import config as C
from scout.data.preprocess import load_meta
from scout.data.splits import load_splits
from scout.io import write_json
from triage import config as T
from triage.geometry import case_props, geom_for_case, load_plans


def window_stats(ds, cfg, ids, plans, pre):
    ns, shapes = [], []
    for cid in ids:
        p = pre / plans["data_identifier"] / f"{cid}.pkl"
        if not p.exists():
            continue
        g = geom_for_case(load_meta(cfg, cid), plans, case_props(pre, plans["data_identifier"], cid))
        ns.append(g.n_windows(float(cfg.triage.step)))
        shapes.append(g.heavy)
    if not ns:
        return None
    n = np.asarray(ns)
    return {"cases": len(ns), "N_median": float(np.median(n)), "N_p10": float(np.percentile(n, 10)), "N_p90": float(np.percentile(n, 90)), "N_max": int(n.max()),
            "N_min": int(n.min()), "heavy_shape_median": np.median(np.asarray(shapes), 0).tolist(),
            "passes_default_median": float(np.median(n) * int(cfg.triage.mirror_passes))}


def inventory(ds, log=print):
    cfg = T.load(ds)
    split = load_splits(ds, cfg)
    out = {"ds": ds}
    pre = T.nnunet_preprocessed(ds)
    nn_split = json.loads((pre / "splits_final.json").read_text())[0]
    out["val_equals_nnunet_fold0_val"] = sorted(nn_split["val"]) == sorted(split["val"])
    plans = load_plans(pre)
    out["plans"] = plans
    out["heavies"] = {}
    for h in cfg.triage.heavies:
        vd = T.heavy_val_dir(ds, h, cfg)
        md = T.heavy_model_dir(ds, h, cfg)
        have = {p.name[:-7] for p in vd.glob("*.nii.gz")} if vd.exists() else set()
        out["heavies"][h] = {"model_dir": str(md), "checkpoint": (md / f"fold_{int(cfg.triage.heavies[h].fold)}" / "checkpoint_final.pth").exists(),
                             "val_preds": len(have & set(split["val"])), "val_missing": sorted(set(split["val"]) - have)[:5],
                             "test_preds": len(list((C.paths(ds)["results"] / h / "predictions").glob("*.nii.gz")))}
    sp = C.variant_paths(ds, "mamba")
    out["scout"] = {"checkpoint": (sp["scout"] / "best.pt").exists(), "temperature": (sp["temperature"] / "temperature.json").exists(),
                    "pred_val": sum((sp["scout_pred"] / f"{c}.npz").exists() for c in split["val"]),
                    "pred_test": sum((sp["scout_pred"] / f"{c}.npz").exists() for c in split["test"])}
    out["windows_val"] = window_stats(ds, cfg, split["val"], plans, pre)
    out["windows_train"] = window_stats(ds, cfg, split["train"], plans, pre)
    out["segmamba_available"] = (C.paths(ds)["results"] / "segmamba" / "DONE.json").exists()
    out["ok_for_sim"] = bool(out["val_equals_nnunet_fold0_val"] and out["scout"]["temperature"] and out["scout"]["pred_val"] == len(split["val"])
                             and all(v["val_preds"] == len(split["val"]) for v in out["heavies"].values()))
    p = cfg.triage_paths["inventory"]
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, out)
    log(json.dumps(out, indent=1, default=str))
    return out
