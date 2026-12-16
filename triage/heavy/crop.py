import time
from pathlib import Path

import numpy as np

from triage.geometry import axis_map
from triage.heavy.v13 import LogitBlend, device_for, evaluate13, prepare
from triage.heavy.worker import LightMap, sync


def crop_starts(geom, box, xshape, patch, step):
    if box is None:
        return []
    lo, hi = box
    hl, hh = [0.0] * 3, [0.0] * 3
    for j in range(3):
        k, flip = geom.axes[j]
        n = geom.native_shape[j]
        a, b = (n - hi[j], n - lo[j]) if flip else (lo[j], hi[j])
        hl[k] = (a - geom.bbox_lo[k]) / geom.ratio[k]
        hh[k] = (b - geom.bbox_lo[k]) / geom.ratio[k]
    per = []
    for k in range(3):
        size, p = int(xshape[k]), int(patch[k])
        if size <= p:
            per.append([0])
            continue
        a = int(np.clip(np.floor(hl[k]), 0, size))
        b = int(np.clip(np.ceil(hh[k]), 0, size))
        length = max(b - a, p)
        a = min(a, size - length)
        per.append([a + s for s in geom.steps(length, p, step)])
    return [(i, j, m) for i in per[0] for j in per[1] for m in per[2]]


def crop13_case(heavy, c, spec, force_cpu=False):
    sv = spec["save"]
    tta = bool(sv["tta"])
    s = prepare(heavy, c, spec, force_cpu)
    del s["greedy"]
    n_grid = len(s["grid"])
    dev, _ = device_for(heavy, s, spec, 0, force_cpu)
    x = s["x"].to(dev)
    t0 = time.perf_counter()
    starts = crop_starts(s["geom"], c["roi"], x.shape[1:], heavy.patch, float(spec["step"]))
    t_sel = time.perf_counter() - t0
    extra = len(heavy.flips)
    blend = LogitBlend(heavy.n_out, x.shape[1:], x.device)
    sync()
    t1 = time.perf_counter()
    for st in starts:
        lg = heavy.window(x, st)
        if tta:
            lg = heavy.mirrored(x, st, lg)
        blend.add(st, lg, s["g"])
    sync()
    t_net = time.perf_counter() - t1
    light = LightMap(s["P"].to(heavy.device), axis_map(s["geom"], s["space"]), s["data_shape"], heavy.device)
    t2 = time.perf_counter()
    r, seg = evaluate13(heavy, blend, light, 0.0, s["revert"], s["props"], s["gt"], spec["n_classes"])
    t3 = time.perf_counter()
    out = Path(sv["dir"]) / f"{c['case']}{heavy.p.dataset_json['file_ending']}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    heavy.p.plans_manager.image_reader_writer_class().write_seg(np.ascontiguousarray(seg.cpu().numpy()), str(tmp), s["props"])
    tmp.rename(out)
    passes = len(starts) * (1 + (extra if tta else 0))
    win = {"case": c["case"], "starts": [list(v) for v in starts], "n_grid": n_grid, "default_passes": n_grid * (1 + extra), "no_mirror_passes": n_grid}
    info = {"case": c["case"], "k0_dice": float("nan"), "acc_device": str(x.device), "preprocess_s": s["t_pre"], "select_s": t_sel, "network_s": t_net,
            "export_s": t3 - t2, "saved": str(out), "saved_k": len(starts), "saved_mirrored": len(starts) if tta else 0, "saved_passes": passes,
            "default_passes": n_grid * (1 + extra), "saved_dice": r["mean_dice"], "saved_dice_per_class": r["dice"]}
    return [], [win], info
