import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from triage.fuse import Blend, seg_dice, window_profile
from triage.gain import router_field
from triage.geometry import ScoutSpace, axis_map, geom_for_case, props_from_nnunet
from triage.heavy.monai_heavy import load_heavy
from triage.heavy.worker import CachedLight, LightMap, class_volumes, free_gb, risk_mass, sync
from triage.loop import absent_labels, delta_labels, delta_regions, pick, presence, price, region_labels
from triage.place import Layout


class HeavyCache:
    def __init__(self, heavy, x, dev, tapers, n_h, floor_h):
        self.heavy, self.x, self.dev, self.tapers, self.n_h, self.floor_h = heavy, x, dev, tapers, n_h, floor_h
        self.q, self.R = {}, {}
        self.network_s = 0.0

    def get(self, st):
        if st not in self.q:
            sync()
            t0 = time.perf_counter()
            lg = self.heavy.window(self.x, st)
            q = self.heavy.prob(lg)
            for t in self.tapers:
                rho = window_profile(self.heavy.patch, st, self.x.shape[1:], t, self.heavy.device)
                self.R[(st, t)] = risk_mass(self.heavy, q, rho, self.n_h, self.floor_h)
            q_mir = self.heavy.prob(self.heavy.mirrored(self.x, st, lg)).to(self.dev, torch.float16)
            sync()
            self.network_s += time.perf_counter() - t0
            self.q[st] = (q.to(self.dev, torch.float16), q_mir)
        return self.q[st]

    def risk(self, st, taper, n_h=None, floor_h=None):
        self.get(st)
        return self.R[(st, taper)]


def mirrors(cache, starts, taper, kappa, lam, extra, n_h, floor_h):
    if kappa <= 0:
        return set()
    if kappa >= 1e9:
        return set(starts)
    return {s for s in starts if kappa * cache.risk(s, taper, n_h, floor_h) >= extra * lam}


def build_blend(heavy, cache, starts, mir, shape, taper, dev):
    blend = Blend(heavy.n_out, shape, dev, torch.float16)
    for s in starts:
        q_id, q_mir = cache.get(s)
        blend.add(s, q_mir if s in mir else q_id, window_profile(heavy.patch, s, shape, taper, dev))
    return blend


def closed_loop(heavy, cache, start0, lam, kappa, taper, var, ctx):
    shape = ctx["shape"]
    chosen = list(start0)
    mir = mirrors(cache, chosen, taper, kappa, lam, ctx["extra"], ctx["n_h"], ctx["floor_h"])
    rounds = 0
    for _ in range(int(var["rounds"])):
        if len(chosen) >= ctx["k_max"]:
            break
        key = (taper, var.get("mode", "price"), bool(var["follow"]), var.get("band", "rim"), bool(var.get("m2_presence", True)), frozenset(chosen), frozenset(mir))
        comps = ctx["price_cache"].get(key)
        if comps is None:
            blend = build_blend(heavy, cache, chosen, mir, shape, taper, ctx["dev"])
            rv = ctx["revert"]
            lab_h = blend.heavy_label(heavy.regions, rv).to(heavy.device)
            trust = blend.den[rv].to(heavy.device)
            absent = ctx["absent"] if var.get("m2_presence", True) else torch.zeros_like(ctx["absent"])
            if var.get("mode") == "presence":
                comps = presence(lab_h, ctx["lab_l"], trust, heavy.n_out, heavy.regions)
            else:
                comps = price(lab_h, ctx["lab_l"], trust, ctx["dmat"], absent, float(taper), ctx["margin"][taper], bool(var["follow"]), var.get("band", "rim"))
            if not var.get("m2_presence", True):
                comps = [(v, c, n, False) for v, c, n, _ in comps]
            del blend, lab_h, trust
            off = [s.start for s in ctx["revert"]]
            comps = [(v, [c[a] + off[a] for a in range(3)], n, p) for v, c, n, p in comps]
            ctx["price_cache"][key] = comps
        new = pick(comps, lam, heavy.patch, shape, set(chosen))[: max(0, ctx["k_max"] - len(chosen))]
        if not new:
            break
        rounds += 1
        chosen += new
        mir |= mirrors(cache, new, taper, kappa, lam, ctx["extra"], ctx["n_h"], ctx["floor_h"])
    return chosen, mir, rounds


def evaluate(heavy, blend, plight, beta, unity, revert, props, gt, n_classes):
    def chan(c):
        pi = blend.channel(c, plight(c), beta, revert, unity)
        return torch.logit(pi, eps=1e-6) if heavy.regions else torch.log(pi.clamp_min(1e-6))

    seg = heavy.export_gpu(chan, props, numpy=False)
    return seg, seg_dice(seg, gt, heavy.regions, n_classes)


def write_seg(heavy, seg, path, props):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    heavy.p.plans_manager.image_reader_writer_class().write_seg(np.ascontiguousarray(seg.cpu().numpy()), str(tmp), props)
    tmp.rename(out)


def scout_labels(plight, n_out, regions):
    if regions:
        return region_labels(torch.stack([plight(c).float() for c in range(n_out)]))
    best = plight(0).float()
    lab = torch.zeros(best.shape, dtype=torch.long, device=best.device)
    for c in range(1, n_out):
        pc = plight(c).float()
        m = pc > best
        best = torch.where(m, pc, best)
        lab[m] = c
    return lab


def fit2_case(heavy, c, spec, force_cpu=False):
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
    need = (vox * (4 * heavy.n_out + 12 + 4 * x.shape[0] + 24) + 2 * 2 * k_max * heavy.n_out * patch_vox) / 2**30
    dev = torch.device("cpu") if force_cpu or free_gb() - need < spec["reserve_gb"] else heavy.device
    x = x.to(dev)
    space = ScoutSpace(c["meta"], int(spec["pool"]))
    plight = CachedLight(LightMap(P.to(heavy.device), axis_map(geom, space), data.shape[1:], heavy.device), heavy.n_out, dev)
    scale = float(np.prod(space.step)) / float(np.prod(geom.ratio))
    n_h, floor_h = class_volumes(P, heavy.regions, scale, spec["floors"], heavy.device)
    extra = len(heavy.flips)
    lab_l = scout_labels(plight, heavy.n_out, heavy.regions).to(heavy.device)
    ctx = {"shape": tuple(x.shape[1:]), "revert": revert, "dev": dev, "extra": extra, "n_h": n_h, "floor_h": floor_h, "k_max": k_max, "lab_l": lab_l,
           "dmat": delta_regions(n_h, floor_h) if heavy.regions else delta_labels(n_h, floor_h), "absent": absent_labels(lab_l, 4 if heavy.regions else heavy.n_out),
           "margin": {float(t): [max(1, int(round(float(t) * p / 2))) for p in heavy.patch] for t in spec["tapers"]}, "price_cache": {}}
    cache = HeavyCache(heavy, x, dev, [float(t) for t in spec["tapers"]], n_h, floor_h)
    fields = {"r": None}
    for kind, path in c.get("fields", {}).items():
        fields[kind] = torch.from_numpy(np.load(path).astype(np.float32))
    rows, wins, saved = [], [], []
    t_eval = 0.0
    for taper in [float(t) for t in spec["tapers"]]:
        lay = Layout(c["meta"], geom, int(spec["pool"]), taper)
        orders = {}
        for kind in sorted({v["risk"] for v in spec["variants"]}):
            t1 = time.perf_counter()
            f = router_field("risk", P, spec["ds"], np.ones(len(spec["floors"])), np.asarray(spec["floors"])) if kind == "r" else fields[kind]
            st, g = lay.order(lay.field(f), min(n_grid, 2 * k_max))
            orders[kind] = ([tuple(int(v) for v in s) for s in st[:k_max]], [float(v) for v in g[:k_max]], time.perf_counter() - t1)
            wins.append({"case": c["case"], "taper": taper, "risk": kind, "starts": orders[kind][0], "gains": orders[kind][1], "select_s": orders[kind][2],
                         "n_grid": n_grid, "default_passes": n_grid * (1 + extra), "no_mirror_passes": n_grid})
        seen = {}
        for var in spec["variants"]:
            if var.get("tapers") is not None and taper not in [float(t) for t in var["tapers"]]:
                continue
            starts, gains, _ = orders[var["risk"]]
            kappas = var.get("kappas") or spec["kappas"]
            betas = var.get("betas") or spec["betas"]
            lams = spec["lambdas"][var["risk"]][str(taper)]
            for li, lam in enumerate(lams):
                if var.get("lam_i") is not None and li not in var["lam_i"]:
                    continue
                K0 = sum(1 for g in gains if g >= lam)
                for kappa in [float(k) for k in kappas]:
                    t1 = time.perf_counter()
                    if int(var["rounds"]) > 0 and K0 > 0:
                        chosen, mir, rounds = closed_loop(heavy, cache, starts[:K0], float(lam), kappa, taper, var, ctx)
                    else:
                        chosen = list(starts[:K0])
                        mir = mirrors(cache, chosen, taper, kappa, float(lam), extra, n_h, floor_h)
                        rounds = 0
                    t_loop = time.perf_counter() - t1
                    key = (taper, bool(var["unity"]), tuple(chosen), frozenset(mir))
                    res = seen.setdefault(key, {})
                    blend = None
                    for beta in [float(b) for b in betas]:
                        sv = [x for x in spec.get("save", []) if x["variant"] == var["name"] and float(x["taper"]) == taper and int(x["lam_i"]) == li
                              and float(x["kappa"]) == kappa and float(x["beta"]) == beta]
                        if beta in res and not sv:
                            continue
                        t1 = time.perf_counter()
                        if blend is None:
                            blend = build_blend(heavy, cache, chosen, mir, ctx["shape"], taper, dev) if chosen else Blend(heavy.n_out, ctx["shape"], dev)
                        seg, d = evaluate(heavy, blend, plight, beta, bool(var["unity"]), revert, props, gt, spec["n_classes"])
                        res[beta] = d
                        for x in sv:
                            write_seg(heavy, seg, Path(x["dir"]) / f"{c['case']}{heavy.p.dataset_json['file_ending']}", props)
                            saved.append({"variant": var["name"], "dir": x["dir"], "taper": taper, "lam_i": li, "lam": float(lam), "kappa": kappa, "beta": beta,
                                          "starts": [list(q) for q in chosen], "mirrored": [list(q) for q in mir], "k0": K0, "rounds": rounds,
                                          "passes": len(chosen) + extra * len(mir), "dice": float(np.mean(d))})
                        del seg
                        t_eval += time.perf_counter() - t1
                    del blend
                    for beta in [float(b) for b in betas]:
                        d = res[beta]
                        rows.append({"case": c["case"], "variant": var["name"], "taper": taper, "lam_i": li, "lam": float(lam), "kappa": kappa, "beta": beta,
                                     "k0": K0, "k": len(chosen), "followups": len(chosen) - K0, "rounds": rounds, "mirrored": len(mir),
                                     "passes": len(chosen) + extra * len(mir), "truncated": K0 == len(starts) and len(starts) < n_grid, "n_grid": n_grid,
                                     "mean_dice": float(np.mean(d)), "dice": d, "loop_s": t_loop})
    info = {"case": c["case"], "acc_device": str(dev), "preprocess_s": t_pre, "network_s": cache.network_s, "eval_s": t_eval, "unique_windows": len(cache.q),
            "saved": saved}
    return rows, wins, info


def fit2(spec):
    out = Path(spec["out"])
    side = out.with_name(out.stem + "_windows.jsonl")
    done = {json.loads(x)["case"] for x in side.read_text().splitlines() if x.strip()} if side.exists() else set()
    heavy = load_heavy(spec["model_dir"], spec["fold"], "cuda")
    for c in spec["cases"]:
        if c["case"] in done:
            continue
        t0 = time.perf_counter()
        rows = None
        try:
            rows, wins, info = fit2_case(heavy, c, spec)
        except torch.cuda.OutOfMemoryError:
            pass
        if rows is None:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"fit2 {c['case']}: GPU out of memory, retrying with caches on CPU", flush=True)
            rows, wins, info = fit2_case(heavy, c, spec, force_cpu=True)
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(side, "a") as f:
            for w in wins:
                f.write(json.dumps({**w, **info}) + "\n")
        print(f"fit2 {c['case']}: {len(rows)} rows, {info['unique_windows']} windows run, network {info['network_s']:.0f}s eval {info['eval_s']:.0f}s, "
              f"{time.perf_counter() - t0:.0f}s on {info['acc_device']}", flush=True)
