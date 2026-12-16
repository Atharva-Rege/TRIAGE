import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from triage import config as T
from scout import config as C
from scout.data.index import load_index
from scout.data.splits import load_splits
from scout.io import write_json
from scout.timing import write_done

ENV_ROOT = C.ROOT / "envs"


def method_specs(ds, cfg):
    b = C.load_baselines()
    nn_name = b.nnunet.dataset_names[ds]
    nn_res = C.paths(ds)["nnunet"] / "results" / nn_name
    um_res = C.paths(ds)["umamba"] / "results" / b.umamba.dataset_names[ds]
    job = C.paths(ds)["nnunet"] / "jobs" / f"{ds}.json"
    tr = b.nnunet.smoke_trainer if cfg.smoke else b.nnunet.trainer
    specs = [
        ("scout_only", "scout", "triage.timing.runners.light", [0], "mamba", None),
        ("nnunet_3d_fullres", "nnunet", "triage.timing.runners.nnunet", [0, 1], nn_res / f"{tr}__nnUNetPlans__3d_fullres", job),
        ("nnunet_2d", "nnunet", "triage.timing.runners.nnunet", [0, 1], nn_res / f"{tr}__nnUNetPlans__2d", job),
        ("umamba_bot", "umamba", "triage.timing.runners.nnunet", [0, 1], um_res / "nnUNetTrainerUMambaBot__nnUNetPlans__3d_fullres", job),
        ("segmamba", "segmamba", "triage.timing.runners.segmamba", [0, 1], C.paths(ds)["segmamba"], job),
        ("e2enet", "e2enet", "triage.timing.runners.e2enet", [0, 1], C.work_root() / "data" / "e2enet", C.work_root() / "data" / "e2enet" / "jobs" / f"{ds}.json"),
        # 2026-11-10: SegMamba-V2 (our run of the public repo; same preprocessing and runner as SegMamba, V2 network, stock mamba_ssm in envs/umamba)
        ("segmambav2", "umamba", "triage.timing.runners.segmamba", [0, 1], C.work_root() / "data" / "segmambav2" / ds, job),
    ]
    # 2026-11-23: FLARE23 (Huang et al.) patched nnU-Net 2.1.1 predictor on our 3d_fullres fold 0 (published-segmenter comparator; its runner is not part of this release); no mirroring by design
    specs.append(("flare23pred", "nnunet", "triage.timing.runners.flare23", [0], C.ROOT / "data" / "flare23pred" / ds / "model", job))
    # 2026-11-23: LightM-UNet (Liao et al.; authors' nnU-Net 2.1.1 copy on PYTHONPATH, envs/umamba; comparator runner not part of this release)
    specs.append(("lightmunet", "umamba", "triage.timing.runners.lightmunet", [0, 1],
                  C.ROOT / "data" / "lightmunet" / "results" / nn_name / "nnUNetTrainerLightMUNet__nnUNetPlans__3d_fullres", job))
    if (nn_res / f"{tr}__nnUNetPlans__3d_cascade_fullres" / "fold_0" / "checkpoint_final.pth").exists():  # 2026-11-10: nnU-Net's own two-stage cascade
        specs.append(("nnunet_cascade", "nnunet", "triage.timing.runners.nnunet_cascade", [0, 1], nn_res / f"{tr}__nnUNetPlans__3d_lowres", job))
    specs.insert(1, ("triage_light", "scout", "triage.timing.runners.light", [0], "mamba", None))
    for h, e in cfg.triage.heavies.items():
        md = T.heavy_model_dir(ds, h, cfg)
        sp = triage_spec(ds, h, cfg) if cfg.triage_paths["root"].exists() else None
        if sp is not None and json.loads(Path(sp).read_text())["selected"] is not None:
            specs += [(f"triage_{h}", e.env, "triage.timing.runners.triage", [0], md, sp), (f"triage_fast_{h}", e.env, "triage.timing.runners.triage", [0], md, sp)]
        specs += [(f"{h}_gpuexport", e.env, "triage.timing.runners.triage", [0, 1], md, sp), (f"{h}_fast", e.env, "triage.timing.runners.triage", [0, 1], md, sp)]
        if sp is not None:  # scout-guided crop cascade (triage/crop.py): heavy grid over the scout's box + roi_margin_mm, with and without mirroring
            specs += [(f"crop_{h}", e.env, "triage.timing.runners.triage", [0, 1], md, sp)]
        spg = triage_specgrid(ds, h, cfg)
        if spg is not None:  # heavy-grid fallback point (triage/grid12.py): the headline point where v1.2 has none
            specs += [(f"triagegrid_{h}", e.env, "triage.timing.runners.triage", [0], md, spg), (f"triagegrid_fast_{h}", e.env, "triage.timing.runners.triage", [0], md, spg)]
        sp12 = triage_spec12(ds, h, cfg)
        if sp12 is not None:  # v1.2 point: the headline point on KiTS23, Pancreas, TotalSegmentator and Liver
            specs += [(f"triage12_{h}", e.env, "triage.timing.runners.triage", [0], md, sp12), (f"triage12_fast_{h}", e.env, "triage.timing.runners.triage", [0], md, sp12)]
        sp13 = triage_spec13(ds, h, cfg)
        if sp13 is not None:
            specs += [(f"triage13_{h}", e.env, "triage.timing.runners.triage", [0], md, sp13), (f"triage13_fast_{h}", e.env, "triage.timing.runners.triage", [0], md, sp13)]
    if (nn_res / f"{tr}__nnUNetPlans__3d_lowres" / "fold_0" / "checkpoint_final.pth").exists():
        specs.insert(2, ("nnunet_3d_lowres", "nnunet", "triage.timing.runners.nnunet", [0, 1], nn_res / f"{tr}__nnUNetPlans__3d_lowres", job))
    return specs


def triage_spec(ds, heavy, cfg):
    from scout.data.preprocess import load_meta
    from scout.data.splits import load_splits
    from triage.gain import class_floors
    from triage.heavy.run import raw_images
    from triage.lock import lock_entry, lock_path
    from triage.pipeline import META_KEYS, write_light

    out = cfg.triage_paths["timing"] / f"triage_{heavy}_spec.json"
    sel = lock_entry(ds, heavy)["selected"] if lock_path(ds, heavy).exists() else None  # None: no v1 lock; spec still serves crop/grid/heavy runs
    split = load_splits(ds, cfg)
    ids = split["val"][: int(cfg.triage.timing.volumes)]
    ld = write_light(ds, ids)
    floors = class_floors([load_meta(cfg, c) for c in split["train"]], ds, float(cfg.triage.sim.floor_percentile))
    spec = {"ds": ds, "fold": int(cfg.triage.heavies[heavy].fold), "selected": sel, "router": str(cfg.triage.test.router), "pool": int(cfg.triage.sim.pool),
            "step": float(cfg.triage.step), "k_max": int(cfg.triage.fit.k_max), "floors": floors.tolist(), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "roi_margin_mm": float(cfg.triage.sim.roi_margin_mm),
            "cases": [{"case": c, "images": raw_images(ds, heavy, c, "val", cfg), "light": str(ld / f"{c}.npy"), "meta": {k: load_meta(cfg, c)[k] for k in META_KEYS},
                       "roi_meta": {k: load_meta(cfg, c)[k] for k in ("crop_lo", "crop_hi", "native_shape", "spacing")}}  # crop cascade box (triage.sim)
                      for c in ids]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec))
    return out


def triage_spec12(ds, heavy, cfg):
    """Timing spec at the v1.2 locked point (triage/test12.py check12); None if the pair has no v1.2 lock or v1.2 declined."""
    from triage.test12 import check12

    base = cfg.triage_paths["timing"] / f"triage_{heavy}_spec.json"
    if not base.exists():
        return None
    try:
        sel = check12(ds, heavy)[1]
    except Exception:
        return None
    spec = json.loads(base.read_text())
    spec.update({"selected": sel, "version": "v12"})
    out = cfg.triage_paths["timing"] / f"triage12_{heavy}_spec.json"
    out.write_text(json.dumps(spec))
    return out


def triage_spec13(ds, heavy, cfg):
    from triage.fit13 import LOCKS, v13

    lp = LOCKS / f"v13_{ds}_{heavy}.json"
    base = cfg.triage_paths["timing"] / f"triage_{heavy}_spec.json"
    if not lp.exists() or not base.exists():
        return None
    sel = json.loads(lp.read_text())["pairs"][ds][heavy]["selected"]
    if sel is None:
        return None
    spec = json.loads(base.read_text())
    v = v13()
    spec.update({"selected": sel, "k_max": int(v["k_max"]), "stride": int(v["stride"]), "version": "v13"})
    out = cfg.triage_paths["timing"] / f"triage13_{heavy}_spec.json"
    out.write_text(json.dumps(spec))
    return out


def triage_specgrid(ds, heavy, cfg):
    """Timing spec at the heavy-grid fallback lock (results/triage/locks/grid_<ds>_<heavy>.json); run by the v13 path of the runner."""
    from triage.fit13 import v13
    from triage.grid12 import lock_path as grid_lock

    lp, base = grid_lock(ds, heavy), cfg.triage_paths["timing"] / f"triage_{heavy}_spec.json"
    if not lp.exists() or not base.exists():
        return None
    sel = json.loads(lp.read_text())["pairs"][ds][heavy]["selected"]
    spec = json.loads(base.read_text())
    v = v13()
    spec.update({"selected": sel, "k_max": int(v["k_max"]), "stride": int(v["stride"]), "version": "v13"})
    out = cfg.triage_paths["timing"] / f"triagegrid_{heavy}_spec.json"
    out.write_text(json.dumps(spec))
    return out


def available(name, model_dir):
    if model_dir is None:
        return True
    if name in ("scout_only", "triage_light"):
        return True
    p = Path(model_dir)
    if name in ("segmamba", "segmambav2"):
        return any(p.rglob("best_model_*.pt"))
    if name == "e2enet":
        return any(p.rglob("*model_final_checkpoint.model"))  # E2ENet saves {Tconv}_model_final_checkpoint.model
    return (p / "fold_0" / "checkpoint_final.pth").exists()


def disk_load_seconds(ds, idx, cases):
    from triage.light import load_case_arrays

    return [load_case_arrays(idx["cases"][c], ds)[1] for c in cases]


def aggregate(raw, out_csv):
    rows = [json.loads(x) for x in Path(raw).read_text().splitlines() if x.strip()]
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], int(r.get("tta", 0))), []).append(r)
    stage_keys = sorted({k for r in rows for k in r.get("stages", {})})
    out = []
    for (m, tta), rs in sorted(groups.items()):
        per_case = {}
        for r in rs:
            per_case.setdefault(r["case"], []).append(r["seconds"])
        med = np.array([np.median(v) for v in per_case.values()])
        q1, q3, p90 = np.percentile(med, [25, 75, 90])
        ej = [r["energy_j"] for r in rs if r.get("energy_j") is not None]
        out.append({"method": m, "tta": tta, "n_volumes": len(per_case), "repeats": max(r["repeat"] for r in rs) + 1,
                    "median_s": float(np.median(med)), "iqr_lo_s": float(q1), "iqr_hi_s": float(q3), "p90_s": float(p90),
                    "energy_j_median": float(np.median(ej)) if ej else None, "peak_gb": float(max(r["peak_mem_gb"] for r in rs)),
                    "params": int(rs[0].get("params", 0)), "gpu_util_during": rs[-1]["during"].get("gpu_util_mean"),
                    "gpu_util_before": rs[-1]["before"].get("gpu_util_mean"), "other_processes": rs[-1]["during"].get("other_processes"),
                    "other_mem_mb": rs[-1]["during"].get("other_mem_mb"),
                    **{k: rs[0][k] for k in ("gpu_mem_used_start_mb", "other_mem_start_mb", "shared") if k in rs[0]},  # 2026-11-23: flare23 runner
                    **({"shared": 1} if os.environ.get("TIMING_SHARED") == "1" and "shared" not in rs[0] else {}),  # 2026-11-23 CMPB: shared-GPU runs (opt-in)
                    **{f"{k}_median": float(np.median([r["stages"][k] for r in rs if k in r.get("stages", {})])) for k in stage_keys
                       if any(k in r.get("stages", {}) for r in rs)}})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for o in out for k in o)), restval="")
        w.writeheader()
        w.writerows(out)
    return out


def run_timing(ds, methods=None, dry_run=False, log=print, gpu=None, ttas_only=None, repeats=None, steps=None):
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    n = int(os.environ.get("TIMING_VOLUMES") or cfg.triage.timing.volumes)  # 2026-11-22: fewer volumes for the slowest baselines
    cases = load_splits(ds, cfg)["val"][:n]
    tdir = Path(os.environ["TRIAGE_TIMING_DIR"]) / ds if os.environ.get("TRIAGE_TIMING_DIR") else cfg.triage_paths["timing"]
    tdir.mkdir(parents=True, exist_ok=True)
    cases_p = tdir / "cases.json"
    cases_p.write_text(json.dumps(cases))
    raw = tdir / "controlled_raw.jsonl"
    gpu = gpu if gpu is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    t0 = time.time()
    if not dry_run:
        loads = disk_load_seconds(ds, idx, cases)
        write_json(tdir / "disk_load.json", {"median_s": float(np.median(loads)), "mean_s": float(np.mean(loads)), "cases": cases})
        log(f"timing {ds}: disk load median {np.median(loads):.2f}s per volume")
    ran = []
    for name, env, module, ttas, model_dir, conf in method_specs(ds, cfg):
        if methods and name not in methods:
            continue
        py = ENV_ROOT / env / "bin" / "python"
        if not py.exists() or not available(name, model_dir):
            log(f"timing {ds}: {name} unavailable (env {env} or model {model_dir} missing), skipped")
            continue
        knobs = [(t, st) for t in ttas if ttas_only is None or t in ttas_only for st in ((steps or [0.5]) if env != "scout" else [0.5])]
        for tta, stp in knobs:
            mname = name if abs(stp - 0.5) < 1e-9 else f"{name}@s{stp:g}"
            cmd = [str(py), "-m", module, "--ds", ds, "--cases", str(cases_p), "--out", str(raw), "--method", mname,
                   "--repeats", str(int(repeats or cfg.triage.timing.repeats)), "--tta", str(tta), "--step", str(stp)]
            if model_dir is not None:
                cmd += ["--model-dir", str(model_dir)]
            if conf is not None:
                cmd += ["--config", str(conf)]
            if dry_run:
                cmd.append("--dry-run")
            env_vars = dict(os.environ)
            env_vars["PYTHONPATH"] = str(C.ROOT) + (f":{C.ROOT / 'third_party' / 'SegMamba'}" if env == "segmamba" else "") + \
                (f":{C.ROOT / 'third_party' / 'E2ENet-Medical'}" if env == "e2enet" else "")
            env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env_vars["TIMING_GPU_INDEX"] = str(gpu)
            if name == "flare23pred":  # 2026-11-23: their nnunetv2 copy shadows the stock install for this runner only
                env_vars["PYTHONPATH"] += f":{C.ROOT / 'third_party' / 'FLARE23'}"
            if name == "lightmunet":  # 2026-11-23: authors' nnunetv2 copy first, so it shadows U-Mamba's editable install in envs/umamba
                env_vars["PYTHONPATH"] = f"{C.ROOT / 'third_party' / 'LightM-UNet' / 'lightm-unet'}:" + env_vars["PYTHONPATH"]
            if env == "umamba":
                env_vars["SCOUT_PATCH_PATHS"] = "1"
            if name == "segmambav2":  # SegMamba repo + V2 models + extra packages, V2 network switch
                env_vars["PYTHONPATH"] += f":{C.ROOT / 'third_party' / 'SegMamba'}:{C.ROOT / 'third_party' / 'SegMamba-V2' / 'brats23'}:{C.ROOT / 'envs' / 'segmambav2_extra'}"
                env_vars["SEGMAMBA_V2"] = "1"
                env_vars["SEGMAMBA_REPO"] = str(C.ROOT / "third_party" / "SegMamba")
            log(f"timing {ds}: {mname} tta={tta}{' (dry run)' if dry_run else ''}")
            if not dry_run and raw.exists():
                keep = [x for x in raw.read_text().splitlines() if x.strip() and not (json.loads(x)["method"] == mname and int(json.loads(x).get("tta", 0)) == tta)]
                raw.write_text("".join(k + "\n" for k in keep))
            r = subprocess.run(cmd, env=env_vars, cwd=str(C.ROOT))
            if r.returncode != 0:
                log(f"timing {ds}: {mname} tta={tta} failed with code {r.returncode}")
                continue
            ran.append((mname, tta))
    if dry_run or not raw.exists():
        return None
    res = aggregate(raw, tdir / "controlled.csv")
    write_done(tdir, {"stage": "timing", "cases": cases, "methods": [list(x) for x in ran]}, {"seconds": time.time() - t0})
    for r in res:
        log(f"timing {ds}: {r['method']:20s} tta={r['tta']} median {r['median_s']:.3f}s [{r['iqr_lo_s']:.3f}, {r['iqr_hi_s']:.3f}] peak {r['peak_gb']:.1f} GB")
    return res
