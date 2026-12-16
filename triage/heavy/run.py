import json
import os
import subprocess
import time

import numpy as np

from triage.envs import env_python, nnunet_env
from scout import config as C
from scout.data.splits import load_splits
from scout.io import read_jsonl, write_json
from triage import config as T


def gpu_free_gb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return {int(a): int(b) / 1024 for a, b in (x.split(",") for x in out.strip().splitlines())}


def forced_gpu():
    v = os.environ.get("TRIAGE_GPU")
    if v is None:
        p = C.CONFIG_DIR / "gpu.yaml"
        v = (C.read_yaml("gpu.yaml") or {}).get("only") if p.exists() else None
    return None if v is None or str(v).strip() == "" else int(v)


def pick_gpu(need_gb, gpu=None, wait_s=120, log=print):
    need_gb = float(os.environ.get("TRIAGE_MIN_FREE_GB", need_gb))
    f = forced_gpu()
    gpu = gpu if f is None else f
    while True:
        free = gpu_free_gb()
        best = int(gpu) if gpu is not None else max(free, key=free.get)
        if free[best] >= need_gb:
            return best
        log(f"heavy: GPU {best} has {free[best]:.1f} GB free, need {need_gb:.0f} GB; waiting {wait_s}s")
        time.sleep(wait_s)


def raw_images(ds, heavy, cid, split, cfg):
    h = cfg.triage.heavies[heavy]
    name = C.load_baselines()[h.root].dataset_names[ds]
    d = C.paths(ds)[h.root] / "raw" / name / ("imagesTr" if split == "val" else "imagesTs")
    files = sorted(str(f) for f in d.glob(f"{cid}_[0-9][0-9][0-9][0-9].nii.gz"))
    if not files:
        raise FileNotFoundError(f"no raw images for {cid} in {d}")
    return files


def heavy_env(ds, heavy, gpu, cfg):
    h = cfg.triage.heavies[heavy]
    env = nnunet_env(h.root, C.paths(ds)[h.root], gpu, False)
    if h.env == "nnunet":
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return env


def reproduce(ds, heavy, n_cases=None, gpu=None, log=print):
    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    hc = cfg.triage.heavy
    ids = load_splits(ds, cfg)["val"][: n_cases or None]
    ref = T.heavy_val_dir(ds, heavy, cfg)
    out = T.paths(ds)["root"] / "heavy" / heavy / "reproduce.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = {"model_dir": str(T.heavy_model_dir(ds, heavy, cfg)), "fold": int(h.fold), "step": float(cfg.triage.step), "mirror": True,
            "reserve_gb": float(hc.reserve_gb), "out": str(out),
            "cases": [{"case": c, "images": raw_images(ds, heavy, c, "val", cfg), "ref": str(ref / f"{c}.nii.gz")} for c in ids]}
    sp = out.parent / "reproduce_spec.json"
    sp.write_text(json.dumps(spec, indent=1))
    g = pick_gpu(float(hc.min_free_gb), gpu, log=log)
    log(f"heavy reproduce {ds}/{heavy}: {len(ids)} val cases on GPU {g}")
    r = subprocess.run([env_python(h.env), "-m", "triage.heavy.worker", str(sp)], env=heavy_env(ds, heavy, g, cfg), cwd=str(C.ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"heavy worker failed with code {r.returncode}")
    rows = [x for x in read_jsonl(out) if x["case"] in set(ids)]
    tol = float(hc.reproduce_min_dice)
    summ = {"ds": ds, "heavy": heavy, "cases": len(rows), "min_case_dice_vs_ref": min(x["mean_dice_vs_ref"] for x in rows),
            "mean_case_dice_vs_ref": float(np.mean([x["mean_dice_vs_ref"] for x in rows])), "tolerance": tol,
            "pass": all(x["mean_dice_vs_ref"] >= tol for x in rows), "median_windows": float(np.median([x["windows"] for x in rows])),
            "median_s": {k: float(np.median([x[k] for x in rows])) for k in ("read_s", "preprocess_s", "network_s", "export_s")},
            "max_peak_gb": max(x["peak_gb"] for x in rows), "acc_devices": sorted({x["acc_device"] for x in rows})}
    write_json(out.parent / "reproduce_summary.json", summ)
    m = summ["median_s"]
    log(f"heavy reproduce {ds}/{heavy}: {'PASS' if summ['pass'] else 'FAIL'} min case Dice vs saved {summ['min_case_dice_vs_ref']:.5f} (bound {tol}); "
        f"median s/vol read {m['read_s']:.1f} pre {m['preprocess_s']:.1f} net {m['network_s']:.1f} export {m['export_s']:.1f}")
    return summ
