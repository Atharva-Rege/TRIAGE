import os
import subprocess
import time

import numpy as np

from triage.envs import base_env, env_python, nnunet_env
from scout import config as C
from scout.data.index import load_index
from scout.data.splits import load_splits
from scout.io import load_nifti, write_json
from triage import config as T
from triage.sim import Confusion

SETTINGS = {"tta1_s0.5": (1, 0.5), "tta0_s0.5": (0, 0.5), "tta0_s0.75": (0, 0.75), "tta0_s1": (0, 1.0)}
EXTRA_SETTINGS = {"tta1_s1": (1, 1.0), "tta0_s0.8": (0, 0.8)}
ALL_SETTINGS = {**SETTINGS, **EXTRA_SETTINGS}
BASELINE_SETTING = {"nnunet_3d_fullres": "tta1_s0.5", "umamba_bot": "tta0_s0.5", "segresnet": "tta1_s0.5"}


def knob_tag(heavy, setting):
    return heavy if BASELINE_SETTING.get(heavy) == setting else f"{heavy}_{setting}"


def register_test(ds, log=print):
    from scout.timing import write_done

    cfg = T.load(ds)
    ids = load_splits(ds, cfg)["test"]
    out = []
    for heavy in cfg.triage.heavies:
        for s in ALL_SETTINGS:
            tag = knob_tag(heavy, s)
            src = knob_dir(ds, heavy, "test", s)
            if tag == heavy or not all((src / f"{c}.nii.gz").exists() for c in ids):
                continue
            d = C.paths(ds)["results"] / tag
            d.mkdir(parents=True, exist_ok=True)
            link = d / "predictions"
            if not link.exists():
                os.symlink(src, link)
            if not (d / "DONE.json").exists():
                write_done(d, {"tag": tag, "heavy": heavy, "setting": s, "cases": ids})
                log(f"knobs {ds}: registered {tag} ({len(ids)} test predictions)")
            out.append(tag)
    return out


def knob_dir(ds, heavy, split, setting):
    return T.paths(ds)["root"] / "knobs" / heavy / split / setting


def input_dir(ds, heavy, split, cfg):
    h = cfg.triage.heavies[heavy]
    work = C.paths(ds)[h.root]
    name = C.load_baselines()[h.root].dataset_names[ds]
    ids = load_splits(ds, cfg)[split]
    src = work / "raw" / name / ("imagesTr" if split == "val" else "imagesTs")
    d = T.paths(ds)["root"] / "knobs" / f"_input_{h.root}_{split}"
    d.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.nii.gz"):
        cid = f.name[: f.name.rindex("_")]
        if cid in ids and not (d / f.name).exists():
            os.symlink(f, d / f.name)
    return d, ids


def predict(ds, heavy, split, setting, gpu, log=print):
    cfg = T.load(ds)
    h = cfg.triage.heavies[heavy]
    tta, step = ALL_SETTINGS[setting]
    out = knob_dir(ds, heavy, split, setting)
    if h.root == "monai":
        ids = load_splits(ds, cfg)[split]
        if all((out / f"{c}.nii.gz").exists() for c in ids):
            log(f"knobs {ds}/{heavy}/{split}/{setting}: present")
            return
        t0 = time.time()
        cmd = [env_python(h.env), "-m", "triage.heavy.segresnet", "predict", "--ds", ds, "--split", split, "--setting", setting, "--out", str(out)]
        log(f"knobs {ds}/{heavy}/{split}/{setting}: {' '.join(cmd[2:])}")
        if subprocess.run(cmd, env=base_env({}, gpu), cwd=str(C.ROOT)).returncode != 0:
            raise RuntimeError(f"knob predict failed: {setting}")
        write_json(out / "_wall.json", {"seconds": time.time() - t0, "cases": len(ids), "tta": tta, "step": step})
        return
    inp, ids = input_dir(ds, heavy, split, cfg)
    if all((out / f"{c}.nii.gz").exists() for c in ids):
        log(f"knobs {ds}/{heavy}/{split}/{setting}: present")
        return
    b = C.load_baselines()[h.root]
    work = C.paths(ds)[h.root]
    env = nnunet_env(h.root, work, gpu, False)
    cmd = [env_python(b.env), "-m", "triage.heavy.launch", b.entry_points.predict, "-i", str(inp), "-o", str(out), "-d", str(b.dataset_ids[ds]),
           "-c", str(h.configuration), "-f", str(int(h.fold)), "-tr", str(h.trainer), "-step_size", str(step), "-npp", "4", "-nps", "4"]
    if not tta:
        cmd.append("--disable_tta")
    t0 = time.time()
    log(f"knobs {ds}/{heavy}/{split}/{setting}: {' '.join(cmd[-14:])}")
    r = subprocess.run(cmd, env=env, cwd=str(C.ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"knob predict failed: {setting}")
    write_json(out / "_wall.json", {"seconds": time.time() - t0, "cases": len(ids), "tta": tta, "step": step})


def evaluate(ds, heavy, split, settings, log=print):
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    ids = load_splits(ds, cfg)[split]
    n_classes = 4 if ds == "brats" else len(idx["classes"])
    res = {}
    for s in settings:
        d = T.heavy_val_dir(ds, heavy, cfg) if (s == "tta1_s0.5" and split == "val") else knob_dir(ds, heavy, split, s)
        if not all((d / f"{c}.nii.gz").exists() for c in ids):
            continue
        per = {}
        for cid in ids:
            gt = load_nifti(idx["cases"][cid]["label"], dtype=np.uint8).data
            pr = load_nifti(d / f"{cid}.nii.gz", dtype=np.uint8).data
            per[cid] = Confusion(gt, pr, ds, n_classes).dice()
        res[s] = {"mean_dice": float(np.mean(list(per.values()))), "per_case": per}
    base = res.get("tta1_s0.5")
    for s, r in res.items():
        if base:
            diff = np.array([r["per_case"][c] - base["per_case"][c] for c in ids])
            r["delta_vs_default"] = float(diff.mean())
        log(f"knobs {ds}/{heavy}/{split}: {s:10s} mean Dice {r['mean_dice']:.4f}" + (f"  delta vs default {r['delta_vs_default']:+.4f}" if base else ""))
    write_json(T.paths(ds)["root"] / "knobs" / heavy / split / "summary.json", {s: {k: v for k, v in r.items() if k != "per_case"} for s, r in res.items()})
    return res


if __name__ == "__main__":
    import sys

    from triage.heavy.run import forced_gpu

    ds, heavy, split, gpu = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    gpu = gpu if forced_gpu() is None else str(forced_gpu())
    for s in sys.argv[5:]:
        if not (s == "tta1_s0.5" and split == "val"):
            predict(ds, heavy, split, s, gpu)
    evaluate(ds, heavy, split, ["tta1_s0.5"] + [s for s in sys.argv[5:] if s != "tta1_s0.5"])
