import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from triage.fuse import Blend, seg_dice, to_heavy, window_profile
from triage.gain import gain_labels, gain_regions, router_field
from triage.geometry import ScoutSpace, axis_map, geom_for_case, props_from_nnunet
from triage.heavy.monai_heavy import load_heavy
from triage.place import Layout


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def free_gb():
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info()[0] / 2**30


def full_grid(heavy, data, step, mirror, reserve_gb, force_cpu):
    x, revert = heavy.pad(data)
    need = ((heavy.n_out + 1) * 2 + x.shape[0] * 4) * float(np.prod(x.shape[1:])) / 2**30
    dev = torch.device("cpu") if force_cpu or free_gb() - need < reserve_gb else heavy.device
    x = x.to(dev)
    starts = heavy.grid(x.shape[1:], step)
    g = heavy.gaussian(dev)
    blend = Blend(heavy.n_out, x.shape[1:], dev)
    for st in starts:
        lg = heavy.window(x, st)
        if mirror:
            lg = heavy.mirrored(x, st, lg)
        blend.add(st, lg.to(dev), g)
    logits = blend.mean()[(slice(None),) + revert]
    return logits, len(starts), [int(v) for v in x.shape[1:]], str(dev)


def run_grid(heavy, data, step, mirror, reserve_gb, retries=3, wait_s=60):
    force_cpu = False
    for attempt in range(retries + 1):
        try:
            return full_grid(heavy, data, step, mirror, reserve_gb, force_cpu)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if attempt == retries:
                raise
            if force_cpu:
                print(f"heavy: OOM with CPU accumulators, waiting {wait_s}s", flush=True)
                time.sleep(wait_s)
            force_cpu = True


def dice(seg, ref, labels):
    out = {}
    for lab in labels:
        a, b = seg == lab, ref == lab
        s = int(a.sum()) + int(b.sum())
        out[str(lab)] = 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s
    return out


def reproduce(spec):
    out = Path(spec["out"])
    done = {json.loads(x)["case"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    heavy = load_heavy(spec["model_dir"], spec["fold"], "cuda")
    passes_per_window = 1 + len(heavy.flips) if spec["mirror"] else 1
    for c in spec["cases"]:
        if c["case"] in done:
            continue
        t0 = time.perf_counter()
        img, props = heavy.read(c["images"])
        t1 = time.perf_counter()
        data, props = heavy.preprocess(img, props)
        t2 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        sync()
        t3 = time.perf_counter()
        logits, n, padded, dev = run_grid(heavy, data, spec["step"], spec["mirror"], spec["reserve_gb"])
        sync()
        t4 = time.perf_counter()
        seg = heavy.export(logits, props)
        t5 = time.perf_counter()
        ref = heavy.read_seg(c["ref"])
        if seg.shape != ref.shape:
            raise RuntimeError(f"{c['case']}: shape {seg.shape} vs reference {ref.shape}")
        d = dice(seg, ref, heavy.labels)
        row = {"case": c["case"], "windows": n, "passes": n * passes_per_window, "padded_shape": padded, "acc_device": dev,
               "read_s": t1 - t0, "preprocess_s": t2 - t1, "network_s": t4 - t3, "export_s": t5 - t4, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
               "mean_dice_vs_ref": float(np.mean(list(d.values()))), "min_dice_vs_ref": float(min(d.values())),
               "voxel_mismatch": int((seg != ref).sum()), "dice_vs_ref": d, "params": heavy.params()}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"heavy {c['case']}: {n} windows on {dev}, mean Dice vs ref {row['mean_dice_vs_ref']:.5f}, read {row['read_s']:.1f}s "
              f"pre {row['preprocess_s']:.1f}s net {row['network_s']:.1f}s export {row['export_s']:.1f}s peak {row['peak_gb']:.1f} GB", flush=True)
        del logits, data


class LightMap:
    def __init__(self, P, amap, shape, device):
        self.P, self.amap, self.shape, self.device = P, amap, [int(v) for v in shape], device

    def __call__(self, c):
        return to_heavy(self.P[c:c + 1], self.amap, self.shape, self.device)[0]


def blended_logits(heavy, blend, light, beta, revert):
    def chan(c):
        pi = blend.channel(c, light(c), beta, revert)
        return torch.logit(pi, eps=1e-6) if heavy.regions else torch.log(pi.clamp_min(1e-6))

    return chan


def evaluate_point(heavy, blend, light, beta, revert, props, gt, n_classes, check_cpu):
    t0 = time.perf_counter()
    chan = blended_logits(heavy, blend, light, beta, revert)
    seg = heavy.export_gpu(chan, props, numpy=False)
    sync()
    out = {"beta": float(beta), "export_gpu_s": time.perf_counter() - t0, "dice": seg_dice(seg, gt, heavy.regions, n_classes)}
    if check_cpu:
        full = torch.stack([chan(c).cpu() for c in range(heavy.n_out)])
        ref = torch.from_numpy(heavy.export(full, props)).to(seg.device)
        del full
        out["gpu_vs_cpu_export"] = float(np.mean(seg_dice(seg, ref, heavy.regions, n_classes)))
        out["gpu_vs_cpu_mismatch"] = int((seg != ref).sum())
    out["mean_dice"] = float(np.mean(out["dice"]))
    return out


def run_case(heavy, c, spec, force_cpu=False):
    t0 = time.perf_counter()
    img, props = heavy.read(c["images"])
    data, props = heavy.preprocess(img, props)
    t_pre = time.perf_counter() - t0
    geom = geom_for_case(c["meta"], heavy.plans_dict(), props_from_nnunet(props))
    if geom.heavy != [int(v) for v in data.shape[1:]]:
        raise RuntimeError(f"{c['case']}: heavy shape {list(data.shape[1:])} vs geometry {geom.heavy}")
    P = torch.from_numpy(np.load(c["light"]).astype(np.float32))
    n_grid = geom.n_windows(float(spec["step"]))
    gt = torch.from_numpy(np.ascontiguousarray(heavy.read_seg(c["gt"]))).to(heavy.device)
    x, revert = heavy.pad(data)
    vox = float(np.prod(x.shape[1:]))
    need = vox * (2 * heavy.n_out + 2 + 4 * x.shape[0] + 24) / 2**30
    dev = torch.device("cpu") if force_cpu or free_gb() - need < spec["reserve_gb"] else heavy.device
    x = x.to(dev)
    rows = []
    for ti, taper in enumerate(spec["tapers"]):
        t1 = time.perf_counter()
        lay = Layout(c["meta"], geom, int(spec["pool"]), float(taper))
        field = lay.field(router_field(spec["router"], P, spec["ds"], np.asarray(c["phi"]), np.asarray(spec["floors"])))
        starts, gains = lay.order(field, min(n_grid, 2 * int(spec["k_max"])))
        starts = [tuple(int(v) for v in st) for st in starts[: int(spec["k_max"])]]
        t_sel = time.perf_counter() - t1
        light = LightMap(P.to(heavy.device), axis_map(geom, lay.space), data.shape[1:], heavy.device)
        k_points = sorted({k for k in spec["k_points"] if k <= len(starts)})
        for mi, mode in enumerate(spec["mirror_modes"]):
            blend = Blend(heavy.n_out, x.shape[1:], dev, torch.float16)
            passes, t_net = 0, 0.0
            for i in range(k_points[-1] + 1):
                if i in k_points:
                    for bi, beta in enumerate(spec["betas"]):
                        if i == 0 and (ti or mi or bi):
                            continue
                        check = bool(spec["check_cpu_export"]) and i == 0
                        r = evaluate_point(heavy, blend, light, beta, revert, props, gt, spec["n_classes"], check)
                        rows.append({"case": c["case"], "mirror": mode, "taper": taper, "k": i, "passes": passes, "network_s": t_net,
                                     "gain_k": float(gains[i - 1]) if i > 0 else None, "select_s": t_sel, "n_order": len(starts), **r})
                if i == k_points[-1]:
                    break
                sync()
                t1 = time.perf_counter()
                st = starts[i]
                lg = heavy.window(x, st)
                passes += 1
                if mode == "all":
                    lg = heavy.mirrored(x, st, lg)
                    passes += len(heavy.flips)
                blend.add(st, heavy.prob(lg), window_profile(heavy.patch, st, x.shape[1:], taper, dev))
                sync()
                t_net += time.perf_counter() - t1
            del blend
    for r in rows:
        r.update({"preprocess_s": t_pre, "acc_device": str(dev), "n_grid": n_grid, "heavy_shape": [int(v) for v in data.shape[1:]]})
    return rows


def run_case_safe(heavy, c, spec):
    try:
        return run_case(heavy, c, spec)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"run {c['case']}: GPU out of memory, retrying with accumulators on CPU", flush=True)
        return run_case(heavy, c, spec, force_cpu=True)


def run(spec):
    out = Path(spec["out"])
    done = {json.loads(x)["case"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    heavy = load_heavy(spec["model_dir"], spec["fold"], "cuda")
    for c in spec["cases"]:
        if c["case"] in done:
            continue
        torch.cuda.reset_peak_memory_stats()
        rows = run_case_safe(heavy, c, spec)
        peak = torch.cuda.max_memory_allocated() / 2**30
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps({**r, "peak_gb": peak}) + "\n")
        best = max((r for r in rows if r["k"] == max(x["k"] for x in rows)), key=lambda r: r["mean_dice"])
        k0 = next(r for r in rows if r["k"] == 0)
        print(f"run {c['case']}: K=0 Dice {k0['mean_dice']:.4f}" + (f" (GPU vs CPU export {k0['gpu_vs_cpu_export']:.5f})" if "gpu_vs_cpu_export" in k0 else "")
              + f", K={best['k']} best Dice {best['mean_dice']:.4f} ({best['mirror']}, taper {best['taper']}, beta {best['beta']}), peak {peak:.1f} GB", flush=True)


class CachedLight:
    def __init__(self, light, n, device):
        self.p = torch.stack([light(c).to(device, torch.float16) for c in range(n)])

    def __call__(self, c):
        return self.p[c]


def class_volumes(P, regions, scale, floors, device):
    n = (P > 0.5).flatten(1).sum(1).float() if regions else torch.bincount(P.argmax(0).flatten(), minlength=P.shape[0]).float()
    return (n * scale).to(device), (torch.as_tensor(floors, dtype=torch.float32) * scale).to(device)


def risk_mass(heavy, q, rho, n, floor):
    ones = torch.ones(q.shape[0], device=q.device)
    r = gain_regions(q, ones, floor, n) if heavy.regions else gain_labels(q, ones, floor, n)
    return float((r * rho).sum())


def mirror_set(K, R, kappa, lam, extra):
    if kappa <= 0:
        return ()
    if kappa >= 1e9:
        return tuple(range(K))
    return tuple(i for i in range(K) if kappa * R[i] >= extra * lam)


def fit_case(heavy, c, spec, force_cpu=False):
    t0 = time.perf_counter()
    img, props = heavy.read(c["images"])
    data, props = heavy.preprocess(img, props)
    t_pre = time.perf_counter() - t0
    geom = geom_for_case(c["meta"], heavy.plans_dict(), props_from_nnunet(props))
    if geom.heavy != [int(v) for v in data.shape[1:]]:
        raise RuntimeError(f"{c['case']}: heavy shape {list(data.shape[1:])} vs geometry {geom.heavy}")
    P = torch.from_numpy(np.load(c["light"]).astype(np.float32))
    n_grid = geom.n_windows(float(spec["step"]))
    k_max = int(spec["k_max"])
    gt = torch.from_numpy(np.ascontiguousarray(heavy.read_seg(c["gt"]))).to(heavy.device)
    x, revert = heavy.pad(data)
    vox = float(np.prod(x.shape[1:]))
    patch_vox = float(np.prod(heavy.patch))
    need = (vox * (4 * heavy.n_out + 2 + 4 * x.shape[0] + 24) + 4 * k_max * heavy.n_out * patch_vox) / 2**30
    dev = torch.device("cpu") if force_cpu or free_gb() - need < spec["reserve_gb"] else heavy.device
    x = x.to(dev)
    space = ScoutSpace(c["meta"], int(spec["pool"]))
    plight = CachedLight(LightMap(P.to(heavy.device), axis_map(geom, space), data.shape[1:], heavy.device), heavy.n_out, dev)
    scale = float(np.prod(space.step)) / float(np.prod(geom.ratio))
    n_h, floor_h = class_volumes(P, heavy.regions, scale, spec["floors"], heavy.device)
    extra = len(heavy.flips)
    k0 = evaluate_point(heavy, Blend(heavy.n_out, x.shape[1:], dev, torch.float16), plight, spec["betas"][0], revert, props, gt, spec["n_classes"],
                        bool(spec["check_cpu_export"]))
    rows, wins, saved = [], [], {}
    for taper in spec["tapers"]:
        t_sel = time.perf_counter()
        lay = Layout(c["meta"], geom, int(spec["pool"]), float(taper))
        field = lay.field(router_field(spec["router"], P, spec["ds"], np.asarray(c["phi"]), np.asarray(spec["floors"])))
        starts, gains = lay.order(field, min(n_grid, 2 * k_max))
        starts = [tuple(int(v) for v in st) for st in starts[:k_max]]
        gains = [float(g) for g in gains[:k_max]]
        t_sel = time.perf_counter() - t_sel
        q_id, q_mir, R = [], [], []
        sync()
        t1 = time.perf_counter()
        for st in starts:
            rho = window_profile(heavy.patch, st, x.shape[1:], taper, heavy.device)
            lg = heavy.window(x, st)
            q = heavy.prob(lg)
            R.append(risk_mass(heavy, q, rho, n_h, floor_h))
            q_id.append(q.to(dev, torch.float16))
            q_mir.append(heavy.prob(heavy.mirrored(x, st, lg)).to(dev, torch.float16))
        sync()
        t_net = time.perf_counter() - t1
        wins.append({"case": c["case"], "taper": taper, "starts": starts, "gains": gains, "R": R, "n_grid": n_grid, "network_all_s": t_net, "select_s": t_sel,
                     "default_passes": n_grid * (1 + extra), "no_mirror_passes": n_grid})
        sv = spec.get("save")
        if sv and float(sv["taper"]) == float(taper):
            saved = save_point(heavy, c, sv, spec["lambdas"][str(taper)], starts, gains, R, q_id, q_mir, x.shape[1:], dev, plight, revert, props, gt,
                               spec["n_classes"], n_grid)
        seen = {}
        for li, lam in enumerate(spec["lambdas"][str(taper)]):
            K = sum(1 for g in gains if g >= lam)
            trunc = K == len(starts) and len(starts) < n_grid
            for kappa in spec["kappas"]:
                M = mirror_set(K, R, float(kappa), float(lam), extra)
                key = (K, M)
                if key not in seen:
                    if K == 0:
                        seen[key] = [k0] * len(spec["betas"])
                    else:
                        blend = Blend(heavy.n_out, x.shape[1:], dev, torch.float16)
                        ms = set(M)
                        for i in range(K):
                            blend.add(starts[i], (q_mir if i in ms else q_id)[i], window_profile(heavy.patch, starts[i], x.shape[1:], taper, dev))
                        seen[key] = [evaluate_point(heavy, blend, plight, b, revert, props, gt, spec["n_classes"], False) for b in spec["betas"]]
                        del blend
                for bi, beta in enumerate(spec["betas"]):
                    r = seen[key][bi]
                    rows.append({"case": c["case"], "taper": taper, "lam_i": li, "lam": float(lam), "kappa": float(kappa), "beta": float(beta), "k": K,
                                 "mirrored": len(M), "passes": K + extra * len(M), "truncated": trunc, "n_grid": n_grid, "mean_dice": r["mean_dice"],
                                 "dice": r["dice"]})
        del q_id, q_mir
    k0_check = {k: k0[k] for k in ("gpu_vs_cpu_export", "gpu_vs_cpu_mismatch") if k in k0}
    return rows, wins, {"case": c["case"], "k0_dice": k0["mean_dice"], "acc_device": str(dev), "preprocess_s": t_pre, **k0_check, **saved}


def fuse_free(heavy, K, M, starts, q_id, q_mir, shape, dev, taper):
    """Free-window fusion of save_point: the first K windows, mirrored probabilities for the windows in M, Tukey profile, float16 Blend."""
    blend = Blend(heavy.n_out, shape, dev, torch.float16)
    for i in range(K):
        blend.add(starts[i], (q_mir if i in M else q_id)[i], window_profile(heavy.patch, starts[i], shape, float(taper), dev))
    return blend


def free_point(heavy, x, starts, gains, lam, kappa, taper, n_h, floor_h, dev):
    """Heavy stage of the free-window (v1.2) family at one operating point, running only the passes that point uses (triage.infer).
    Same blend as fit_case + save_point at that point (tests/test_infer.py): K = windows of the greedy order whose gain is >= lambda,
    risk mass of the identity pass under the Tukey profile on the heavy device, mirrored iff mirror_set, float16 probabilities."""
    extra = len(heavy.flips)
    K = sum(1 for g in gains if g >= lam)
    shape = x.shape[1:]
    blend = Blend(heavy.n_out, shape, dev, torch.float16)
    passes, R, flags = 0, [], []
    for i in range(K):
        st = starts[i]
        rho = window_profile(heavy.patch, st, shape, taper, heavy.device)
        lg = heavy.window(x, st)
        q = heavy.prob(lg)
        R.append(risk_mass(heavy, q, rho, n_h, floor_h))
        passes += 1
        m = bool(mirror_set(1, [R[-1]], float(kappa), float(lam), extra))
        if m:
            q = heavy.prob(heavy.mirrored(x, st, lg))
            passes += extra
        flags.append(m)
        blend.add(st, q.to(dev, torch.float16), window_profile(heavy.patch, st, shape, float(taper), dev))
    return blend, K, passes, R, flags


def save_point(heavy, c, sv, lams, starts, gains, R, q_id, q_mir, shape, dev, plight, revert, props, gt, n_classes, n_grid):
    lam = float(lams[int(sv["lam_i"])])
    K = sum(1 for g in gains if g >= lam)
    M = set(mirror_set(K, R, float(sv["kappa"]), lam, len(heavy.flips)))
    blend = fuse_free(heavy, K, M, starts, q_id, q_mir, shape, dev, sv["taper"])
    t0 = time.perf_counter()
    seg = heavy.export_gpu(blended_logits(heavy, blend, plight, float(sv["beta"]), revert), props, numpy=False)
    sync()
    t1 = time.perf_counter()
    d = seg_dice(seg, gt, heavy.regions, n_classes)
    out = Path(sv["dir"]) / f"{c['case']}{heavy.p.dataset_json['file_ending']}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    heavy.p.plans_manager.image_reader_writer_class().write_seg(np.ascontiguousarray(seg.cpu().numpy()), str(tmp), props)
    tmp.rename(out)
    return {"saved": str(out), "saved_k": K, "saved_mirrored": len(M), "saved_passes": K + len(heavy.flips) * len(M), "saved_lam": lam,
            "saved_truncated": K == len(starts) and len(starts) < n_grid, "saved_dice": float(np.mean(d)), "saved_dice_per_class": d,
            "export_gpu_s": t1 - t0, "write_s": time.perf_counter() - t1}


def match_case(heavy, c, spec, force_cpu=False):
    from triage.sim import roi_rank

    t0 = time.perf_counter()
    img, props = heavy.read(c["images"])
    data, props = heavy.preprocess(img, props)
    t_pre = time.perf_counter() - t0
    geom = geom_for_case(c["meta"], heavy.plans_dict(), props_from_nnunet(props))
    if geom.heavy != [int(v) for v in data.shape[1:]]:
        raise RuntimeError(f"{c['case']}: heavy shape {list(data.shape[1:])} vs geometry {geom.heavy}")
    P = torch.from_numpy(np.load(c["light"]).astype(np.float32))
    step, taper, beta = float(spec["step"]), float(spec["taper"]), float(spec["beta"])
    n_grid = geom.n_windows(step)
    gt = torch.from_numpy(np.ascontiguousarray(heavy.read_seg(c["gt"]))).to(heavy.device)
    x, revert = heavy.pad(data)
    vox = float(np.prod(x.shape[1:]))
    need = vox * (2 * heavy.n_out + 2 + 4 * x.shape[0] + 24) / 2**30
    dev = torch.device("cpu") if force_cpu or free_gb() - need < spec["reserve_gb"] else heavy.device
    x = x.to(dev)
    space = ScoutSpace(c["meta"], int(spec["pool"]))
    t1 = time.perf_counter()
    n_roi = None
    if spec["router"].startswith("roi"):
        starts, score = roi_rank(c["roi"], geom, geom.grid(step))
        n_roi = sum(1 for v in score if v > 0)
        k = n_roi if spec["router"] == "roi_full" else int(c["match"]["k"])
    else:
        lay = Layout(c["meta"], geom, int(spec["pool"]), taper)
        field = lay.field(router_field(spec["router"], P, spec["ds"], np.ones(len(spec["floors"])), np.asarray(spec["floors"])))
        k = int(c["match"]["k"])
        starts, _ = lay.order(field, min(n_grid, max(2 * k, 1)))
    starts = [tuple(int(v) for v in st) for st in starts[:k]]
    k = len(starts)
    m = k if spec["router"] == "roi_full" else min(int(c["match"]["m"]), k)
    t_sel = time.perf_counter() - t1
    scale = float(np.prod(space.step)) / float(np.prod(geom.ratio))
    n_h, floor_h = class_volumes(P, heavy.regions, scale, spec["floors"], heavy.device)
    sync()
    t1 = time.perf_counter()
    base, R = [], []
    blend = Blend(heavy.n_out, x.shape[1:], dev, torch.float16)
    for st in starts:
        rho = window_profile(heavy.patch, st, x.shape[1:], taper, heavy.device)
        lg = heavy.window(x, st)
        R.append(risk_mass(heavy, heavy.prob(lg), rho, n_h, floor_h))
        if m == k:
            blend.add(st, heavy.prob(heavy.mirrored(x, st, lg)), window_profile(heavy.patch, st, x.shape[1:], taper, dev))
        else:
            base.append(lg)
    if m < k:
        mset = set(sorted(range(k), key=lambda i: -R[i])[:m])
        for i, st in enumerate(starts):
            lg = heavy.mirrored(x, st, base[i]) if i in mset else base[i]
            blend.add(st, heavy.prob(lg), window_profile(heavy.patch, st, x.shape[1:], taper, dev))
    sync()
    t_net = time.perf_counter() - t1
    del base
    light = LightMap(P.to(heavy.device), axis_map(geom, space), data.shape[1:], heavy.device)
    sv = {"taper": taper, "beta": beta, "dir": spec["save_dir"]}
    seg_info = write_point(heavy, c, sv, blend, light, revert, props, gt, spec["n_classes"])
    info = {"case": c["case"], "router": spec["router"], "k": k, "mirrored": m, "passes": k + len(heavy.flips) * m, "n_grid": n_grid,
            "default_passes": n_grid * (1 + len(heavy.flips)), "starts": starts, "R": R, "preprocess_s": t_pre, "select_s": t_sel, "network_s": t_net,
            "n_roi": n_roi, "acc_device": str(dev), "k0_dice": float("nan"), **seg_info}
    return [], [], info


def write_point(heavy, c, sv, blend, light, revert, props, gt, n_classes):
    t0 = time.perf_counter()
    seg = heavy.export_gpu(blended_logits(heavy, blend, light, float(sv["beta"]), revert), props, numpy=False)
    sync()
    t1 = time.perf_counter()
    d = seg_dice(seg, gt, heavy.regions, n_classes)
    out = Path(sv["dir"]) / f"{c['case']}{heavy.p.dataset_json['file_ending']}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    heavy.p.plans_manager.image_reader_writer_class().write_seg(np.ascontiguousarray(seg.cpu().numpy()), str(tmp), props)
    tmp.rename(out)
    return {"saved": str(out), "saved_dice": float(np.mean(d)), "saved_dice_per_class": d, "export_gpu_s": t1 - t0, "write_s": time.perf_counter() - t1}


def fit(spec):
    out = Path(spec["out"])
    side = out.with_name(out.stem + "_windows.jsonl")
    done = {json.loads(x)["case"] for x in side.read_text().splitlines() if x.strip()} if side.exists() else set()
    heavy = load_heavy(spec["model_dir"], spec["fold"], "cuda")
    for c in spec["cases"]:
        if c["case"] in done:
            continue
        t0 = time.perf_counter()
        if spec["mode"] in ("fit13", "test13", "match13"):
            from triage.heavy.v13 import fit13_case, match13_case, test13_case

            case_fn = {"fit13": fit13_case, "test13": test13_case, "match13": match13_case}[spec["mode"]]
        elif spec["mode"] == "crop13":
            from triage.heavy.crop import crop13_case

            case_fn = crop13_case
        else:
            case_fn = match_case if spec["mode"] == "match" else fit_case
        try:
            rows, wins, info = case_fn(heavy, c, spec)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{spec['mode']} {c['case']}: GPU out of memory, retrying with caches on CPU", flush=True)
            rows, wins, info = case_fn(heavy, c, spec, force_cpu=True)
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(side, "a") as f:
            for w in wins or [{}]:
                f.write(json.dumps({**w, **info}) + "\n")
        k_ = info.get("saved_k", info.get("k"))
        p_ = info.get("saved_passes", info.get("passes"))
        extra = f", saved K={k_} passes {p_} Dice {info['saved_dice']:.4f}" if "saved" in info else ""
        print(f"{spec['mode']} {c['case']}: {len(rows)} rows, K=0 Dice {info['k0_dice']:.4f}{extra}, {time.perf_counter() - t0:.0f}s on {info['acc_device']}",
              flush=True)


def grid_counts(spec):
    out = Path(spec["out"])
    done = {json.loads(x)["case"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    heavy = load_heavy(spec["model_dir"], spec["fold"], "cuda")
    for c in spec["cases"]:
        if c["case"] in done:
            continue
        img, props = heavy.read(c["images"])
        data, _ = heavy.preprocess(img, props)
        x, _ = heavy.pad(data)
        row = {"case": c["case"], "heavy_shape": [int(v) for v in data.shape[1:]], "mirror_passes": 1 + len(heavy.flips),
               "windows": {str(st): len(heavy.grid(x.shape[1:], st)) for st in spec["steps"]}}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    torch.backends.cudnn.benchmark = True
    mode = spec.get("mode", "reproduce")
    if mode == "run":
        run(spec)
    elif mode in ("fit", "test", "match", "fit13", "test13", "match13", "crop13"):
        fit(spec)
    elif mode == "grid":
        grid_counts(spec)
    elif mode == "fit2":
        from triage.heavy.v2 import fit2

        fit2(spec)
    else:
        reproduce(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
