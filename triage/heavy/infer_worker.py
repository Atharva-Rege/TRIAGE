"""Heavy stage of ``triage.infer`` (runs in the heavy model's environment: nnU-Net v2 or U-Mamba).

Input: a spec written by ``triage.infer`` with the operating point, the per-dataset class-size floors, the constants of
``configs/triage.yaml`` / ``configs/triage_v13.yaml`` and, per case, the input images, the scout posterior (``.npy``) and the
scout-grid geometry (``meta``). Output: ``<out_dir>/<case>.nii.gz`` (the heavy model's own writer, input geometry) and ``<case>.json``.

The two families follow the paper's test runners, calling the same functions:
  free       (v1.2, ``triage.test12`` -> worker mode ``test`` -> ``fit_case`` + ``save_point``): ``Layout`` greedy order over freely placed
             windows with the Tukey trust profile, ``free_point`` (the identity and mirrored passes that the point uses, ``mirror_set``),
             probability-space ``Blend`` with ``CachedLight``, ``blended_logits`` + ``heavy.export_gpu``.
  heavy_grid (fallback, ``triage.grid12 test`` -> worker mode ``test13`` -> ``test13_case``): ``prepare`` (risk on the heavy grid,
             ``Greedy``), ``run_windows13``, ``LogitBlend`` with ``LightMap``, ``chan_fn`` + ``heavy.export_gpu``.
Only the dice against a reference is dropped (there is none).
  python -m triage.heavy.infer_worker <spec.json>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from triage.gain import router_field
from triage.geometry import ScoutSpace, axis_map, geom_for_case, props_from_nnunet
from triage.heavy.monai_heavy import load_heavy
from triage.heavy.worker import CachedLight, LightMap, blended_logits, class_volumes, free_gb, free_point, sync
from triage.place import Layout


def write_prediction(heavy, seg, props, out):
    """As save_point / test13_case: the heavy model's image writer, via a temporary name."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    heavy.p.plans_manager.image_reader_writer_class().write_seg(np.ascontiguousarray(seg.cpu().numpy()), str(tmp), props)
    tmp.replace(out)
    return out


def free_case(heavy, c, spec, force_cpu=False):
    """fit_case (setup, selection) + save_point (fusion, export) at the locked point, without the windows the point does not use."""
    op = spec["point"]
    taper, kappa, beta, lam = float(op["tau"]), float(op["kappa"]), float(op["beta"]), float(op["lam"])
    t0 = time.perf_counter()
    img, props = heavy.read(c["images"])
    data, props = heavy.preprocess(img, props)
    t_pre = time.perf_counter() - t0
    geom = geom_for_case(c["meta"], heavy.plans_dict(), props_from_nnunet(props))
    if geom.heavy != [int(v) for v in data.shape[1:]]:
        raise RuntimeError(f"{c['case']}: heavy shape {list(data.shape[1:])} vs geometry {geom.heavy}")
    P = torch.from_numpy(c["P"].astype(np.float32))
    n_grid = geom.n_windows(float(spec["step"]))
    k_max = int(spec["k_max"])
    x, revert = heavy.pad(data)
    vox = float(np.prod(x.shape[1:]))
    need = vox * (4 * heavy.n_out + 2 + 4 * x.shape[0] + 24) / 2**30  # fit_case's estimate without its cache of all k_max windows
    dev = torch.device("cpu") if force_cpu or free_gb() - need < spec["reserve_gb"] else heavy.device
    x = x.to(dev)
    space = ScoutSpace(c["meta"], int(spec["pool"]))
    plight = CachedLight(LightMap(P.to(heavy.device), axis_map(geom, space), data.shape[1:], heavy.device), heavy.n_out, dev)
    scale = float(np.prod(space.step)) / float(np.prod(geom.ratio))
    floors = np.asarray(spec["floors"])
    n_h, floor_h = class_volumes(P, heavy.regions, scale, spec["floors"], heavy.device)
    t1 = time.perf_counter()
    lay = Layout(c["meta"], geom, int(spec["pool"]), taper)
    field = lay.field(router_field(spec["router"], P, spec["ds"], np.ones(len(floors)), floors))
    starts, gains = lay.order(field, min(n_grid, 2 * k_max))
    starts = [tuple(int(v) for v in st) for st in starts[:k_max]]
    gains = [float(g) for g in gains[:k_max]]
    t_sel = time.perf_counter() - t1
    sync()
    t2 = time.perf_counter()
    blend, K, passes, R, flags = free_point(heavy, x, starts, gains, lam, kappa, taper, n_h, floor_h, dev)
    sync()
    t_net = time.perf_counter() - t2
    t3 = time.perf_counter()
    seg = heavy.export_gpu(blended_logits(heavy, blend, plight, beta, revert), props, numpy=False)
    sync()
    t_exp = time.perf_counter() - t3
    wins = [{"start": list(starts[i]), "end": [int(s) + int(p) for s, p in zip(starts[i], heavy.patch)], "gain": gains[i], "risk_mass": R[i],
             "mirrored": flags[i]} for i in range(K)]
    info = {"windows": K, "mirrored": int(sum(flags)), "passes": passes, "n_grid": n_grid, "default_passes": n_grid * (1 + len(heavy.flips)),
            "no_mirror_passes": n_grid, "truncated": K == len(starts) and len(starts) < n_grid, "acc_device": str(dev),
            "timings": {"heavy_read_preprocess_s": t_pre, "select_s": t_sel, "network_s": t_net, "export_s": t_exp}}
    return seg, props, info, wins


def grid_case(heavy, c, spec, force_cpu=False):
    """test13_case at the locked point (heavy-grid fallback)."""
    from triage.heavy.v13 import chan_fn, device_for, mass_tools, prepare, run_windows13

    op = spec["point"]
    kappa, beta, lam = float(op["kappa"]), float(op["beta"]), float(op["lam"])
    s = prepare(heavy, c, spec, force_cpu)
    n_grid = len(s["grid"])
    t0 = time.perf_counter()
    starts, gains = s["greedy"].order(min(int(spec["k_max"]), n_grid), lam)
    t_sel = time.perf_counter() - t0
    del s["greedy"]
    dev, _ = device_for(heavy, s, spec, 0, force_cpu)
    x = s["x"].to(dev)
    g = s["g"]
    n_h, floor_h = mass_tools(heavy, s, spec) if 0 < kappa < 1e9 else (None, None)
    sync()
    t1 = time.perf_counter()
    blend, passes, mirrored, flags = run_windows13(heavy, x, starts, g, kappa, lam, n_h, floor_h, dev)
    sync()
    t_net = time.perf_counter() - t1
    light = LightMap(s["P"].to(heavy.device), axis_map(s["geom"], s["space"]), s["data_shape"], heavy.device)
    t2 = time.perf_counter()
    seg = heavy.export_gpu(chan_fn(heavy, blend, light, beta, s["revert"]), s["props"], numpy=False)
    sync()
    t_exp = time.perf_counter() - t2
    extra = len(heavy.flips)
    wins = [{"start": [int(v) for v in st], "end": [int(v) + int(p) for v, p in zip(st, heavy.patch)], "gain": float(gn), "mirrored": m}
            for st, gn, m in zip(starts, gains, flags)]
    info = {"windows": len(starts), "mirrored": mirrored, "passes": passes, "n_grid": n_grid, "default_passes": n_grid * (1 + extra),
            "no_mirror_passes": n_grid, "acc_device": str(dev),
            "timings": {"heavy_read_preprocess_s": s["t_pre"], "field_s": s["t_field"], "select_s": t_sel, "network_s": t_net, "export_s": t_exp}}
    return seg, s["props"], info, wins


def run_case(heavy, c, spec):
    fn = free_case if spec["family"] == "free" else grid_case
    try:
        return fn(heavy, c, spec)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"infer {c['case']}: GPU out of memory, retrying with accumulators on CPU", flush=True)
        return fn(heavy, c, spec, force_cpu=True)


def run(spec):
    dev = torch.device(spec["device"])
    if dev.type == "cuda" and dev.index is not None:
        torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = True
    t0 = time.perf_counter()
    heavy = load_heavy(spec["model_dir"], int(spec.get("fold", 0)), str(dev))
    t_load = time.perf_counter() - t0
    out_dir = Path(spec["out_dir"])
    ending = heavy.p.dataset_json["file_ending"]
    for c in spec["cases"]:
        c = dict(c, P=np.load(c["light"]))
        t1 = time.perf_counter()
        seg, props, info, wins = run_case(heavy, c, spec)
        out = write_prediction(heavy, seg, props, out_dir / f"{c['case']}{ending}")
        del seg
        rec = json.loads(Path(c["record"]).read_text()) if c.get("record") and Path(c["record"]).exists() else {}
        rec.update({"output": str(out), **{k: v for k, v in info.items() if k != "timings"}})
        rec.setdefault("timings", {}).update(info["timings"])
        rec["timings"]["heavy_case_s"] = time.perf_counter() - t1
        rec["timings"]["heavy_model_load_s"] = t_load
        if spec.get("save_windows"):
            rec["window_list"] = wins
            rec["window_coordinates"] = "voxel index ranges [start, end) in the heavy model's preprocessed (cropped, resampled, padded) array"
        (out_dir / f"{c['case']}.json").write_text(json.dumps(rec, indent=1))
        print(f"infer {c['case']}: {info['windows']} windows ({info['mirrored']} mirrored), {info['passes']} passes "
              f"(heavy TTA {info['default_passes']}), {rec['timings']['heavy_case_s']:.1f}s -> {out}", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run(json.loads(Path(argv[0]).read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
