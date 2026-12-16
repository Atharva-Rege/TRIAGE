import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from triage.timing.common import runner_args, sync, timed_loop


def start_server(ds, cases_path, prefix):
    py = Path(__file__).resolve().parents[3] / "envs" / "scout" / "bin" / "python"
    srv = subprocess.Popen([str(py), "-m", "triage.timing.scout_server", ds, str(cases_path), prefix], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                           env=dict(os.environ), cwd=str(Path(__file__).resolve().parents[3]))
    while True:
        line = srv.stdout.readline()
        if not line:
            raise RuntimeError("scout server exited before it was ready")
        if line.strip() == "ready":
            return srv


def main():
    a = runner_args()
    from triage.fuse import Blend, window_profile
    from triage.gain import router_field
    from triage.geometry import axis_map, geom_for_case, props_from_nnunet
    from triage.heavy.gpu_pre import gpu_preprocess
    from triage.heavy.monai_heavy import load_heavy
    from triage.heavy.worker import LightMap, blended_logits, class_volumes, risk_mass, run_grid
    from triage.place import Layout

    spec = json.load(open(a.config))
    cases = set(json.load(open(a.cases)))
    full = any(a.method.endswith(k) or f"{k}@" in a.method for k in ("_gpuexport", "_fast"))
    fast = "fast" in a.method
    if a.dry_run:
        print(f"DRY triage runner {a.method} tta={a.tta} model={a.model_dir} on {len(cases)} cases")
        return 0
    heavy = load_heavy(a.model_dir, int(spec["fold"]), "cuda")
    torch.backends.cudnn.benchmark = True
    plans = heavy.plans_dict()
    crop = a.method.startswith("crop_")
    s = spec["selected"] if not (crop or full) else None
    v13 = spec.get("version") == "v13"
    taper = None if (v13 or s is None) else float(s["taper"])
    kappa, beta, lam = (float(s["kappa"]), float(s["beta"]), float(s["lam"])) if s is not None else (0.0, 0.0, 0.0)
    extra = len(heavy.flips)
    floors = np.asarray(spec["floors"])
    items = []
    for c in spec["cases"]:
        if c["case"] in cases:
            img, props = heavy.read(c["images"])
            items.append({"case": c["case"], "img": img, "props": props, "P": torch.from_numpy(np.load(c["light"]).astype(np.float32)), "c": c})
    server = start_server(a.ds, a.cases, f"/dev/shm/triage_scout_{os.getpid()}") if fast and not full else None
    if fast:
        prep = heavy.gpu_preprocess if hasattr(heavy, "gpu_preprocess") else (lambda img, props: gpu_preprocess(heavy, img, props))
    else:
        prep = heavy.preprocess

    def fn(it):
        st = {}
        t0 = time.perf_counter()
        if server is not None:
            server.stdin.write(it["case"] + "\n")
            server.stdin.flush()
        data, props = prep(it["img"], copy.deepcopy(it["props"]))
        sync()
        t1 = time.perf_counter()
        st["preprocess"] = t1 - t0
        if full:
            logits, n, _, _ = run_grid(heavy, data, float(a.step), bool(a.tta), float(spec["reserve_gb"]))
            sync()
            t2 = time.perf_counter()
            heavy.export_gpu(logits, props)
            sync()
            st.update({"select": 0.0, "network": t2 - t1, "fuse_export": time.perf_counter() - t2, "windows": n, "passes": n * (1 + extra if a.tta else 1)})
            return {"_stages": st}
        c = it["c"]
        P = it["P"]
        if server is not None:
            reply = server.stdout.readline().split()
            P = torch.from_numpy(np.load(reply[3]).astype(np.float32))
            os.remove(reply[3])
            st["scout"] = float(reply[2])
            st["scout_wait"] = time.perf_counter() - t1
        if fast:
            P = P.to(heavy.device)
        geom = geom_for_case(c["meta"], plans, props_from_nnunet(props))
        if crop:
            return run_crop(c, P, data, props, geom, st, t1)
        if v13:
            return run13(c, P, data, props, geom, st, t1)
        lay = Layout(c["meta"], geom, int(spec["pool"]), taper)
        field = lay.field(router_field(spec["router"], P, spec["ds"], np.ones(len(floors)), floors))
        if fast:
            field = field.cpu()
        starts, gains = lay.order(field, min(geom.n_windows(float(spec["step"])), 2 * int(spec["k_max"])), lam)
        K = sum(1 for g in gains[: int(spec["k_max"])] if g >= lam)
        x, revert = heavy.pad(data)
        x = x.to(heavy.device)
        Pd = P.to(heavy.device)
        n_h, floor_h = None, None
        if 0 < kappa < 1e9:
            scale = float(np.prod(lay.space.step)) / float(np.prod(geom.ratio))
            n_h, floor_h = class_volumes(P, heavy.regions, scale, floors, heavy.device)
        sync()
        t2 = time.perf_counter()
        blend = Blend(heavy.n_out, x.shape[1:], heavy.device, torch.float16)
        passes = 0
        for i in range(K):
            w = tuple(int(v) for v in starts[i])
            rho = window_profile(heavy.patch, w, x.shape[1:], taper, heavy.device)
            lg = heavy.window(x, w)
            passes += 1
            q = heavy.prob(lg)
            if kappa >= 1e9 or (kappa > 0 and kappa * risk_mass(heavy, q, rho, n_h, floor_h) >= extra * lam):
                q = heavy.prob(heavy.mirrored(x, w, lg))
                passes += extra
            blend.add(w, q, rho)
        sync()
        t3 = time.perf_counter()
        light = LightMap(Pd, axis_map(geom, lay.space), data.shape[1:], heavy.device)
        heavy.export_gpu(blended_logits(heavy, blend, light, beta, revert), props)
        sync()
        st.update({"select": t2 - t1, "network": t3 - t2, "fuse_export": time.perf_counter() - t3, "windows": K, "passes": passes})
        return {"_stages": st}

    def run_crop(c, P, data, props, geom, st, t1):
        # scout-guided crop cascade, as triage/crop.py + triage/heavy/crop.py: box of the scout's foreground in native space + margin,
        # the heavy's own step-0.5 grid over the box (mirrored if tta), Gaussian logit blend, scout label outside; box time counts as select
        from triage.geometry import ScoutSpace
        from triage.heavy.crop import crop_starts
        from triage.heavy.v13 import LogitBlend, chan_fn, unit_gaussian
        from triage.sim import light_native, roi_box

        box = roi_box(light_native(P.float().cpu(), c["roi_meta"], spec["ds"]), c["roi_meta"], float(spec["roi_margin_mm"]))
        x, revert = heavy.pad(data)
        x = x.to(heavy.device)
        starts = crop_starts(geom, box, x.shape[1:], heavy.patch, float(a.step))
        g = unit_gaussian(heavy, heavy.device)
        sync()
        t2 = time.perf_counter()
        blend = LogitBlend(heavy.n_out, x.shape[1:], heavy.device)
        for w in starts:
            lg = heavy.window(x, w)
            if a.tta:
                lg = heavy.mirrored(x, w, lg)
            blend.add(w, lg, g)
        sync()
        t3 = time.perf_counter()
        light = LightMap(P.to(heavy.device), axis_map(geom, ScoutSpace(c["meta"], 1)), data.shape[1:], heavy.device)
        heavy.export_gpu(chan_fn(heavy, blend, light, 0.0, revert), props)
        sync()
        st.update({"select": t2 - t1, "network": t3 - t2, "fuse_export": time.perf_counter() - t3, "windows": len(starts),
                   "passes": len(starts) * (1 + (extra if a.tta else 0))})
        return {"_stages": st}

    def run13(c, P, data, props, geom, st, t1):
        from triage.geometry import ScoutSpace
        from triage.heavy.v13 import Greedy, LogitBlend, chan_fn, risk_heavy, unit_gaussian

        x, revert = heavy.pad(data)
        x = x.to(heavy.device)
        space = ScoutSpace(c["meta"], 1)
        field = risk_heavy(P, spec, geom, space, data.shape[1:], x.shape[1:], revert, heavy.device)
        grid = heavy.grid(x.shape[1:], float(spec["step"]))
        g = unit_gaussian(heavy, heavy.device)
        starts, _ = Greedy(field, grid, g, int(spec["stride"])).order(min(int(spec["k_max"]), len(grid)), lam)
        del field
        n_h, floor_h = None, None
        if 0 < kappa < 1e9:
            scale = float(np.prod(space.step)) / float(np.prod(geom.ratio))
            n_h, floor_h = class_volumes(P, heavy.regions, scale, floors, heavy.device)
        sync()
        t2 = time.perf_counter()
        blend = LogitBlend(heavy.n_out, x.shape[1:], heavy.device)
        passes = 0
        for w in starts:
            lg = heavy.window(x, w)
            passes += 1
            if kappa >= 1e9 or (kappa > 0 and kappa * risk_mass(heavy, heavy.prob(lg), g, n_h, floor_h) >= extra * lam):
                lg = heavy.mirrored(x, w, lg)
                passes += extra
            blend.add(w, lg, g)
        sync()
        t3 = time.perf_counter()
        light = LightMap(P.to(heavy.device), axis_map(geom, space), data.shape[1:], heavy.device)
        heavy.export_gpu(chan_fn(heavy, blend, light, beta, revert), props)
        sync()
        st.update({"select": t2 - t1, "network": t3 - t2, "fuse_export": time.perf_counter() - t3, "windows": len(starts), "passes": passes})
        return {"_stages": st}

    timed_loop(items, fn, a.repeats, a.out, a.method, {"tta": int(a.tta), "step": float(a.step), "params": heavy.params()})
    if server is not None:
        server.stdin.write("quit\n")
        server.stdin.flush()
        server.wait(timeout=60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
