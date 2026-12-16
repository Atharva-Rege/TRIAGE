import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from triage.fuse import seg_dice, to_heavy
from triage.gain import router_field
from triage.geometry import ScoutSpace, axis_map, geom_for_case, props_from_nnunet
from triage.heavy.worker import CachedLight, LightMap, class_volumes, free_gb, mirror_set, risk_mass, sync


class LogitBlend:
    def __init__(self, n_cls, shape, device):
        self.num = torch.zeros((n_cls,) + tuple(shape), device=device, dtype=torch.float32)
        self.den = torch.zeros(tuple(shape), device=device, dtype=torch.float32)
        self.lse = None

    def add(self, start, logits, weight):
        sl = tuple(slice(s, s + q) for s, q in zip(start, weight.shape))
        self.num[(slice(None),) + sl] += logits.to(self.num) * weight.to(self.num)
        self.den[sl] += weight.to(self.den)
        self.lse = None

    def mean(self, c, sl):
        return self.num[c][sl] / self.den[sl].clamp_min(1e-30)

    def logsumexp(self, slab=16):
        n, z = self.num.shape[0], self.num.shape[1]
        self.lse = torch.empty(self.den.shape, device=self.num.device, dtype=torch.float32)
        for z0 in range(0, z, slab):
            zs = (slice(z0, z0 + slab),)
            self.lse[zs] = torch.logsumexp(torch.stack([self.mean(k, zs) for k in range(n)]), 0)

    def channel(self, c, p_c, beta, regions, sl):
        if regions:
            q = torch.sigmoid(self.mean(c, sl))
        else:
            if self.lse is None:
                self.logsumexp()
            q = torch.exp(self.mean(c, sl) - self.lse[sl])
        den = self.den[sl]
        p = p_c.to(self.num.device, torch.float32)
        if float(beta) <= 0.0:
            return torch.where(den > 0, q, p)
        return (den * q + float(beta) * p) / (den + float(beta))


def chan_fn(heavy, blend, light, beta, revert):
    def chan(c):
        pi = blend.channel(c, light(c), beta, heavy.regions, revert)
        return torch.logit(pi, eps=1e-6) if heavy.regions else torch.log(pi.clamp_min(1e-6))

    return chan


def evaluate13(heavy, blend, light, beta, revert, props, gt, n_classes):
    seg = heavy.export_gpu(chan_fn(heavy, blend, light, beta, revert), props, numpy=False)
    sync()
    d = seg_dice(seg, gt, heavy.regions, n_classes)
    return {"beta": float(beta), "dice": d, "mean_dice": float(np.mean(d))}, seg


def unit_gaussian(heavy, device):
    g = heavy.gaussian(device).float()
    return g / g.max()


def profiles(g, s):
    out = []
    for k in range(3):
        other = tuple(a for a in range(3) if a != k)
        p = g.amax(dim=other)
        out.append(F.avg_pool1d(p[None, None], s, s, ceil_mode=True)[0, 0] if s > 1 else p)
    return out


class Greedy:
    def __init__(self, field, starts, g, s):
        self.s = s
        self.f = F.avg_pool3d(field[None, None], s, s, ceil_mode=True)[0, 0] * float(s ** 3) if s > 1 else field.clone()
        self.prof = profiles(g, s)
        self.pos = [sorted({int(st[k]) for st in starts}) for k in range(3)]
        self.M = []
        for k in range(3):
            m = torch.zeros((len(self.pos[k]), self.f.shape[k]), dtype=self.f.dtype, device=self.f.device)
            for i, p in enumerate(self.pos[k]):
                a = p // s
                n = min(len(self.prof[k]), self.f.shape[k] - a)
                m[i, a:a + n] = self.prof[k][:n]
            self.M.append(m)

    def values(self):
        t = torch.matmul(self.f, self.M[2].T)
        t = torch.einsum("jb,abk->ajk", self.M[1], t)
        return torch.einsum("ia,ajk->ijk", self.M[0], t)

    def take(self, idx):
        box, w = [], []
        for k in range(3):
            a = self.pos[k][idx[k]] // self.s
            n = min(len(self.prof[k]), self.f.shape[k] - a)
            box.append(slice(a, a + n))
            w.append(self.prof[k][:n])
        cover = w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]
        self.f[tuple(box)] *= 1.0 - cover

    def order(self, k_max, lam=-float("inf")):
        taken = torch.zeros([len(p) for p in self.pos], dtype=torch.bool, device=self.f.device)
        starts, gains = [], []
        for _ in range(int(k_max)):
            v = self.values().masked_fill(taken, -float("inf"))
            best, flat = v.flatten().max(0)
            best = float(best)
            if not np.isfinite(best) or best < lam or best <= 0.0:
                break
            idx = [int(t) for t in np.unravel_index(int(flat), tuple(v.shape))]
            taken[tuple(idx)] = True
            self.take(idx)
            starts.append(tuple(self.pos[k][idx[k]] for k in range(3)))
            gains.append(best)
        return starts, gains


def risk_heavy(P, spec, geom, space, data_shape, padded_shape, revert, device):
    floors = np.asarray(spec["floors"])
    r = router_field(spec["router"], P.to(device), spec["ds"], np.ones(len(floors)), floors).float()
    scale = float(np.prod(space.step)) / float(np.prod(geom.ratio))
    f = to_heavy(r[None], axis_map(geom, space), data_shape, device)[0] / scale
    out = torch.zeros(tuple(int(v) for v in padded_shape), dtype=torch.float32, device=device)
    out[revert] = f
    return out


def prepare(heavy, c, spec, force_cpu):
    t0 = time.perf_counter()
    img, props = heavy.read(c["images"])
    data, props = heavy.preprocess(img, props)
    t_pre = time.perf_counter() - t0
    geom = geom_for_case(c["meta"], heavy.plans_dict(), props_from_nnunet(props))
    if geom.heavy != [int(v) for v in data.shape[1:]]:
        raise RuntimeError(f"{c['case']}: heavy shape {list(data.shape[1:])} vs geometry {geom.heavy}")
    # c["P"] (array) instead of c["light"] (path) and no c["gt"]: triage.infer on new scans; values and order of operations unchanged
    P = torch.from_numpy((c["P"] if "P" in c else np.load(c["light"])).astype(np.float32))
    gt = torch.from_numpy(np.ascontiguousarray(heavy.read_seg(c["gt"]))).to(heavy.device) if c.get("gt") else None
    x, revert = heavy.pad(data)
    space = ScoutSpace(c["meta"], 1)
    t1 = time.perf_counter()
    field = risk_heavy(P, spec, geom, space, data.shape[1:], x.shape[1:], revert, heavy.device)
    grid = heavy.grid(x.shape[1:], float(spec["step"]))
    g = unit_gaussian(heavy, heavy.device)
    greedy = Greedy(field, grid, g, int(spec.get("stride", 2)))
    del field
    return {"props": props, "geom": geom, "P": P, "gt": gt, "x": x, "revert": revert, "space": space, "grid": grid, "g": g, "greedy": greedy,
            "data_shape": data.shape[1:], "t_pre": t_pre, "t_field": time.perf_counter() - t1}


def light_for(heavy, s, dev):
    return CachedLight(LightMap(s["P"].to(heavy.device), axis_map(s["geom"], s["space"]), s["data_shape"], heavy.device), heavy.n_out, dev)


def mass_tools(heavy, s, spec):
    scale = float(np.prod(s["space"].step)) / float(np.prod(s["geom"].ratio))
    return class_volumes(s["P"], heavy.regions, scale, spec["floors"], heavy.device)


def device_for(heavy, s, spec, n_cache, force_cpu):
    vox = float(np.prod(s["x"].shape[1:]))
    need = vox * (6 * heavy.n_out + 10 + 4 * s["x"].shape[0] + 16) / 2**30
    dev = torch.device("cpu") if force_cpu or free_gb() - need < spec["reserve_gb"] else heavy.device
    cache_gb = 2 * n_cache * heavy.n_out * float(np.prod(heavy.patch)) * 2 / 2**30
    cdev = heavy.device if dev.type == "cuda" and free_gb() - need - cache_gb > spec["reserve_gb"] else torch.device("cpu")
    return dev, cdev


def fit13_case(heavy, c, spec, force_cpu=False):
    s = prepare(heavy, c, spec, force_cpu)
    n_grid = len(s["grid"])
    k_max = min(int(spec["k_max"]), n_grid)
    t0 = time.perf_counter()
    # lam_floor (optional, post hoc grid-pair ablation/stress, triage/grid_extra.py): stop the greedy at that price; absent = whole curve (fit)
    starts, gains = s["greedy"].order(k_max, float(spec.get("lam_floor", -float("inf"))))
    t_sel = time.perf_counter() - t0
    del s["greedy"]
    dev, cdev = device_for(heavy, s, spec, len(starts), force_cpu)
    x = s["x"].to(dev)
    shape = x.shape[1:]
    g = s["g"]
    plight = light_for(heavy, s, dev)
    n_h, floor_h = mass_tools(heavy, s, spec)
    extra = len(heavy.flips)
    q_id, q_mir, R = [], [], []
    sync()
    t1 = time.perf_counter()
    for st in starts:
        lg = heavy.window(x, st)
        R.append(risk_mass(heavy, heavy.prob(lg), g, n_h, floor_h))
        q_id.append(lg.to(cdev, torch.float16))
        q_mir.append(heavy.mirrored(x, st, lg).to(cdev, torch.float16))
    sync()
    t_net = time.perf_counter() - t1
    rows, seen = [], {}
    for li, lam in enumerate(spec["lambdas"]):
        K = sum(1 for v in gains if v >= lam)
        trunc = K == len(starts) and len(starts) < n_grid
        for kappa in spec["kappas"]:
            M = mirror_set(K, R, float(kappa), float(lam), extra)
            key = (K, M)
            if key not in seen:
                blend = LogitBlend(heavy.n_out, shape, dev)
                ms = set(M)
                for i in range(K):
                    blend.add(starts[i], (q_mir if i in ms else q_id)[i], g)
                seen[key] = [evaluate13(heavy, blend, plight, b, s["revert"], s["props"], s["gt"], spec["n_classes"])[0] for b in spec["betas"]]
                del blend
            for bi, beta in enumerate(spec["betas"]):
                r = seen[key][bi]
                rows.append({"case": c["case"], "lam_i": li, "lam": float(lam), "kappa": float(kappa), "beta": float(beta), "k": K, "mirrored": len(M),
                             "passes": K + extra * len(M), "truncated": trunc, "n_grid": n_grid, "mean_dice": r["mean_dice"], "dice": r["dice"]})
    full = None
    if len(starts) == n_grid:
        blend = LogitBlend(heavy.n_out, shape, dev)
        for i in range(n_grid):
            blend.add(starts[i], q_mir[i], g)
        full = evaluate13(heavy, blend, plight, 0.0, s["revert"], s["props"], s["gt"], spec["n_classes"])[0]["mean_dice"]
        del blend
    del q_id, q_mir
    win = {"case": c["case"], "starts": [list(v) for v in starts], "gains": gains, "R": R, "n_grid": n_grid, "default_passes": n_grid * (1 + extra),
           "no_mirror_passes": n_grid, "network_all_s": t_net, "select_s": t_sel, "field_s": s["t_field"]}
    info = {"case": c["case"], "k0_dice": next((r["mean_dice"] for r in rows if r["k"] == 0), float("nan")), "acc_device": str(dev), "cache_device": str(cdev),
            "preprocess_s": s["t_pre"], "full_grid_dice": full}
    return rows, [win], info


def run_windows13(heavy, x, starts, g, kappa, lam, n_h, floor_h, dev):
    """Heavy stage of the heavy-grid family at one operating point (test13_case, triage.infer): identity pass on each selected window,
    the seven mirrored passes where kappa * G_w >= 7 * lambda (always for kappa >= 1e9, never for kappa <= 0), Gaussian-weighted logit
    accumulation. Returns the blend, the passes, the number of mirrored windows and the per-window mirroring flags."""
    extra = len(heavy.flips)
    blend = LogitBlend(heavy.n_out, x.shape[1:], dev)
    passes, mirrored, flags = 0, 0, []
    for st in starts:
        lg = heavy.window(x, st)
        passes += 1
        m = bool(kappa >= 1e9 or (kappa > 0 and kappa * risk_mass(heavy, heavy.prob(lg), g, n_h, floor_h) >= extra * lam))
        if m:
            lg = heavy.mirrored(x, st, lg)
            passes += extra
            mirrored += 1
        flags.append(m)
        blend.add(st, lg, g)
    return blend, passes, mirrored, flags


def test13_case(heavy, c, spec, force_cpu=False):
    sv = spec["save"]
    lam, kappa, beta = float(sv["lam"]), float(sv["kappa"]), float(sv["beta"])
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
    extra = len(heavy.flips)
    sync()
    t1 = time.perf_counter()
    blend, passes, mirrored, _ = run_windows13(heavy, x, starts, g, kappa, lam, n_h, floor_h, dev)
    sync()
    t_net = time.perf_counter() - t1
    light = LightMap(s["P"].to(heavy.device), axis_map(s["geom"], s["space"]), s["data_shape"], heavy.device)
    t2 = time.perf_counter()
    r, seg = evaluate13(heavy, blend, light, beta, s["revert"], s["props"], s["gt"], spec["n_classes"])
    t3 = time.perf_counter()
    out = Path(sv["dir"]) / f"{c['case']}{heavy.p.dataset_json['file_ending']}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    heavy.p.plans_manager.image_reader_writer_class().write_seg(np.ascontiguousarray(seg.cpu().numpy()), str(tmp), s["props"])
    tmp.rename(out)
    win = {"case": c["case"], "starts": [list(v) for v in starts], "gains": gains, "n_grid": n_grid, "default_passes": n_grid * (1 + extra), "no_mirror_passes": n_grid}
    info = {"case": c["case"], "k0_dice": float("nan"), "acc_device": str(dev), "preprocess_s": s["t_pre"], "field_s": s["t_field"], "select_s": t_sel,
            "network_s": t_net, "export_s": t3 - t2, "saved": str(out), "saved_k": len(starts), "saved_mirrored": mirrored, "saved_passes": passes,
            "saved_lam": lam, "saved_dice": r["mean_dice"], "saved_dice_per_class": r["dice"]}
    return [], [win], info


def match13_case(heavy, c, spec, force_cpu=False):
    """Router comparison on the heavy-grid family (post hoc, triage/grid_extra.py): the same heavy-grid windows, Gaussian and logit fusion as
    test13_case, but the windows are ranked by another router's field (spec["router"]: entropy, fg, lc, random) or by overlap with the scout's
    ROI box (roi), and each volume gets TRIAGE's own number of windows k and of mirrored windows m; the m mirrored are the k windows with the
    largest heavy risk mass (as triage.heavy.worker.match_case)."""
    from triage.sim import roi_rank

    beta = float(spec["beta"])
    k, m = int(c["match"]["k"]), int(c["match"]["m"])
    roi = spec["router"].startswith("roi")
    s = prepare(heavy, c, {**spec, "router": "risk"} if roi else spec, force_cpu)  # roi has no field; its greedy is unused
    n_grid = len(s["grid"])
    t0 = time.perf_counter()
    if roi:
        starts, _ = roi_rank(c["roi"], s["geom"], s["grid"])
    else:
        starts, _ = s["greedy"].order(min(k, n_grid))
    starts = [tuple(int(v) for v in st) for st in starts[:k]]
    k = len(starts)
    m = min(m, k)
    t_sel = time.perf_counter() - t0
    del s["greedy"]
    dev, _ = device_for(heavy, s, spec, 0, force_cpu)
    x = s["x"].to(dev)
    g = s["g"]
    n_h, floor_h = mass_tools(heavy, s, spec)
    extra = len(heavy.flips)
    sync()
    t1 = time.perf_counter()
    base, R = [], []
    for st in starts:
        lg = heavy.window(x, st)
        R.append(risk_mass(heavy, heavy.prob(lg), g, n_h, floor_h))
        base.append(lg)
    mset = set(sorted(range(k), key=lambda i: -R[i])[:m])
    blend = LogitBlend(heavy.n_out, x.shape[1:], dev)
    for i, st in enumerate(starts):
        blend.add(st, heavy.mirrored(x, st, base[i]) if i in mset else base[i], g)
    del base
    sync()
    t_net = time.perf_counter() - t1
    light = LightMap(s["P"].to(heavy.device), axis_map(s["geom"], s["space"]), s["data_shape"], heavy.device)
    r, seg = evaluate13(heavy, blend, light, beta, s["revert"], s["props"], s["gt"], spec["n_classes"])
    out = Path(spec["save_dir"]) / f"{c['case']}{heavy.p.dataset_json['file_ending']}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    heavy.p.plans_manager.image_reader_writer_class().write_seg(np.ascontiguousarray(seg.cpu().numpy()), str(tmp), s["props"])
    tmp.rename(out)
    win = {"case": c["case"], "router": spec["router"], "starts": [list(v) for v in starts], "R": R, "n_grid": n_grid, "default_passes": n_grid * (1 + extra)}
    info = {"case": c["case"], "k0_dice": float("nan"), "acc_device": str(dev), "preprocess_s": s["t_pre"], "select_s": t_sel, "network_s": t_net,
            "saved": str(out), "saved_k": k, "saved_mirrored": m, "saved_passes": k + extra * m, "saved_dice": r["mean_dice"], "saved_dice_per_class": r["dice"]}
    return [], [win], info
