"""Confirmatory external test of the frozen AMOS TRIAGE operating points on FLARE22 (2026-11-25).
Pre-registration: results/external/flare22/PLAN.md (sha256 in PLAN.sha256). Nothing here is fitted on FLARE22.
Run every step with `python -I scripts/ext_launch.py triage.external <step> ...` (untrusted data).
Steps: prep | scout | run <heavy> | tta <heavy> [setting] | evaluate | report | timing <heavy>"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scout import config as C

DS = "amos"
NAME = "flare22"
DATA = C.ROOT / "data" / "external" / NAME
OUT = C.ROOT / "results" / "external" / NAME
GPU = 0
HEAVIES = ("nnunet_3d_fullres", "umamba_bot")
ORDER = [f"FLARE22_Tr_{i}" for i in (
    "0044 0038 0020 0007 0028 0043 0022 0050 0040 0013 0014 0033 0039 0018 0019 0003 0037 0030 0036 0032 "
    "0027 0005 0023 0006 0026 0029 0001 0047 0024 0042 0046 0049 0015 0041 0017 0002 0048 0045 0012 0034 "
    "0016 0010 0009 0011 0035 0008 0004 0031 0021 0025").split()]
# FLARE22 label -> AMOS class (PLAN.md section 2); AMOS 14 bladder, 15 prostate/uterus are not evaluated
FLARE_TO_AMOS = {1: 6, 2: 2, 3: 1, 4: 10, 5: 8, 6: 9, 7: 11, 8: 12, 9: 4, 10: 5, 11: 7, 12: 13, 13: 3}
EVAL_CLASSES = list(range(1, 14))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# Deviation 1 (PLAN.md): FLARE22 is stored RAS, every AMOS volume LAS; the scout reads voxels as stored, so images and labels are
# reoriented losslessly (axis flip + affine update, no resampling) to LAS, the orientation of all 300 AMOS volumes.
def image_path(cid):
    return DATA / "las" / "imagesTs" / f"{cid}_0000.nii.gz"


def label_path(cid):
    return DATA / "las" / "labels_amos" / f"{cid}.nii.gz"


def reorient():
    import nibabel as nib
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

    for src, dst in ((DATA / "imagesTs" / "{}_0000.nii.gz", image_path), (DATA / "labels_amos" / "{}.nii.gz", label_path)):
        for cid in ORDER:
            out = dst(cid)
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            img = nib.load(str(src).format(cid))
            r = img.as_reoriented(ornt_transform(io_orientation(img.affine), axcodes2ornt("LAS")))
            if "".join(nib.aff2axcodes(r.affine)) != "LAS":
                raise RuntimeError(f"{cid}: reorientation failed")
            nib.save(r, str(out))
    log("reorient: images and labels written in LAS")


def prep():
    import nibabel as nib

    (DATA / "imagesTs").mkdir(parents=True, exist_ok=True)
    (DATA / "labels_amos").mkdir(parents=True, exist_ok=True)
    lut = np.zeros(256, np.uint8)
    for f, a in FLARE_TO_AMOS.items():
        lut[f] = a
    for cid in ORDER:
        src = DATA / "raw" / "Images" / f"{cid}_0000.nii.gz"
        if not image_path(cid).exists():
            image_path(cid).symlink_to(src)
        if label_path(cid).exists():
            continue
        m = nib.load(str(DATA / "raw" / "Masks" / f"{cid}.nii.gz"))
        lab = np.asarray(m.dataobj)
        u = set(np.unique(lab).astype(int).tolist())
        if not u <= set(range(14)):
            raise ValueError(f"{cid}: unexpected labels {u}")
        out = nib.Nifti1Image(lut[lab.astype(np.int64)], m.affine, m.header)
        out.set_data_dtype(np.uint8)
        nib.save(out, str(label_path(cid)))
    log(f"prep: {len(ORDER)} images linked, labels mapped to AMOS indices in {DATA / 'labels_amos'}")


def scout():
    """Light stage with the AMOS scout, exactly as for AMOS test cases: CPU preprocessing (scout.data.preprocess), scout logits
    stored as float16 (as predict_scout), probabilities at the AMOS temperature (as triage.pipeline.write_light).
    The GPU light stage (triage.light.prepare, as in timing) is also timed per volume for the seconds endpoint."""
    import torch

    from scout.data.preprocess import crop_box, to_scout_grid
    from scout.io import load_multichannel, lr_axis, read_json, write_json
    from scout.readout import probs_from_logits
    from triage.light import load_case_arrays, load_light, prepare
    from scout.timing import Timer

    cfg = C.load(DS)
    d = DATA / "scout"
    d.mkdir(parents=True, exist_ok=True)
    model, temp, norm = load_light(DS, cfg, "mamba")
    n = int(cfg.grids.scout)
    for cid in ORDER:
        if (d / f"{cid}.json").exists() and (d / f"{cid}.npy").exists():
            continue
        vol = load_multichannel([str(image_path(cid))])
        lo, hi = crop_box(vol.data, DS, cfg)
        img, grid = to_scout_grid(torch.from_numpy(vol.data), lo, hi, n, DS, norm)
        x = torch.from_numpy(img.numpy().astype(np.float16).astype(np.float32))[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        z = o["logits"][0].float().cpu().numpy().astype(np.float16)
        P = probs_from_logits(torch.from_numpy(z.astype(np.float32)), DS, temp).numpy().astype(np.float16)
        np.save(d / f"{cid}.npy", P)
        # timing of the GPU light stage (image already in memory), warm-up on the first volume
        v16, _ = load_case_arrays({"images": [str(image_path(cid))]}, DS)
        if not hasattr(scout, "_warm"):
            prepare(v16.data, DS, cfg, norm, model, temp)
            scout._warm = True
        tm = Timer(sync=True)
        prepare(v16.data, DS, cfg, norm, model, temp, tm=tm)
        meta = {"case": cid, "native_shape": list(vol.shape), "spacing": vol.spacing.tolist(), "perm": list(vol.perm),
                "affine": np.asarray(vol.affine).tolist(), "lr_axis": lr_axis(vol.affine, vol.perm), "crop_lo": lo.tolist(), "crop_hi": hi.tolist(),
                "scout_grid": grid.to_dict(), "scout_s": tm.total(), "scout_stages": dict(tm.t), "temperature": temp}
        write_json(d / f"{cid}.json", meta)
        log(f"scout {cid}: shape {list(vol.shape)} crop {lo.tolist()}-{hi.tolist()} light stage {tm.total():.2f}s")
    log("scout: done")


def meta(cid):
    return json.loads((DATA / "scout" / f"{cid}.json").read_text())


def floors_amos():
    from scout.data.preprocess import load_meta
    from scout.data.splits import load_splits
    from triage import config as T
    from triage.gain import class_floors

    cfg = T.load(DS)
    return class_floors([load_meta(cfg, c) for c in load_splits(DS, cfg)["train"]], DS, float(cfg.triage.sim.floor_percentile))


def heavy_dir(heavy):
    return OUT / heavy


def run(heavy, n=None):
    """TRIAGE at the locked AMOS v1.2 point, project heavy worker mode 'test' (same spec as triage.test12.run_test12)."""
    from triage.envs import env_python
    from triage import config as T
    from triage.fit import fit_dir
    from triage.heavy.run import heavy_env
    from triage.pipeline import META_KEYS
    from triage.test12 import check12

    cfg = T.load(DS)
    rec, sel = check12(DS, heavy)
    taper = float(sel["taper"])
    lams = json.loads((fit_dir(DS, heavy) / "fit_spec.json").read_text())["lambdas"][str(taper)]
    if abs(float(lams[int(sel["lam_i"])]) - float(sel["lam"])) > 1e-12 * max(1.0, abs(float(sel["lam"]))):
        raise RuntimeError("lambda index does not match the fit grid")
    h = cfg.triage.heavies[heavy]
    d = heavy_dir(heavy)
    d.mkdir(parents=True, exist_ok=True)
    ids = ORDER[: int(n) if n else None]
    floors = floors_amos()
    spec = {"mode": "test", "ds": DS, "model_dir": str(T.heavy_model_dir(DS, heavy, cfg)), "fold": int(h.fold), "reserve_gb": float(cfg.triage.heavy.reserve_gb),
            "out": str(d / "test_rows.jsonl"), "router": str(cfg.triage.test.router), "pool": int(cfg.triage.sim.pool), "step": float(cfg.triage.step),
            "k_max": int(cfg.triage.fit.k_max), "tapers": [taper], "lambdas": {str(taper): lams},
            "kappas": [float(sel["kappa"])], "betas": [float(sel["beta"])], "check_cpu_export": False,
            "n_classes": 16, "floors": floors.tolist(),
            "save": {"taper": taper, "lam_i": int(sel["lam_i"]), "kappa": float(sel["kappa"]), "beta": float(sel["beta"]), "dir": str(d / "pred_triage")},
            "cases": [{"case": c, "images": [str(image_path(c))], "gt": str(label_path(c)), "light": str(DATA / "scout" / f"{c}.npy"),
                       "meta": {k: meta(c)[k] for k in META_KEYS}, "phi": [1.0] * len(floors)} for c in ids]}
    sp = d / "test_spec.json"
    sp.write_text(json.dumps(spec))
    (d / "lock_used.json").write_text(json.dumps({"lock": "results/triage/locks/v12.json", "created": rec["created"], "selected": sel}, indent=1))
    log(f"run {heavy}: {len(ids)} cases on GPU {GPU}, tau {taper} kappa {sel['kappa']:g} beta {sel['beta']:g} lambda {sel['lam']:.4g} (index {sel['lam_i']})")
    env = heavy_env(DS, heavy, GPU, cfg)
    rc = subprocess.run([env_python(h.env), "-I", str(C.ROOT / "scripts" / "ext_launch.py"), "triage.heavy.worker", str(sp)], env=env, cwd=str(OUT)).returncode
    if rc != 0:
        raise RuntimeError(f"heavy worker failed with code {rc}")
    log(f"run {heavy}: done")


SETTINGS = {"tta1_s0.5": (1, 0.5), "tta0_s0.5": (0, 0.5)}


def tta(heavy, setting="tta1_s0.5", n=None):
    """Heavy comparator: the heavy's own nnU-Net predictor (same command as triage.knobs.predict)."""
    import os

    from triage.envs import env_python, nnunet_env
    from triage import config as T

    cfg = T.load(DS)
    h = cfg.triage.heavies[heavy]
    b = C.load_baselines()[h.root]
    mirror, step = SETTINGS[setting]
    ids = ORDER[: int(n) if n else None]
    out = heavy_dir(heavy) / f"pred_{setting}"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (out / f"{c}.nii.gz").exists()]
    if not todo:
        log(f"tta {heavy}/{setting}: present")
        return
    inp = heavy_dir(heavy) / f"_input_{setting}"
    if inp.exists():
        for f in inp.iterdir():
            f.unlink()
    inp.mkdir(parents=True, exist_ok=True)
    for c in todo:
        os.symlink(image_path(c), inp / f"{c}_0000.nii.gz")
    env = nnunet_env(h.root, C.paths(DS)[h.root], GPU, False)
    cmd = [env_python(b.env), "-I", str(C.ROOT / "scripts" / "ext_launch.py"), "triage.heavy.launch", b.entry_points.predict, "-i", str(inp), "-o", str(out),
           "-d", str(b.dataset_ids[DS]), "-c", str(h.configuration), "-f", str(int(h.fold)), "-tr", str(h.trainer), "-step_size", str(step), "-npp", "3", "-nps", "3"]
    if not mirror:
        cmd.append("--disable_tta")
    t0 = time.time()
    log(f"tta {heavy}/{setting}: {len(todo)} cases: {' '.join(cmd[4:])}")
    if subprocess.run(cmd, env=env, cwd=str(OUT)).returncode != 0:
        raise RuntimeError(f"predict failed: {heavy} {setting}")
    (out / "_wall.json").write_text(json.dumps({"seconds": time.time() - t0, "cases": len(todo), "mirror": mirror, "step": step}))
    log(f"tta {heavy}/{setting}: done in {time.time() - t0:.0f}s")


def class_dice(pred, gt):
    out = []
    for c in EVAL_CLASSES:
        a, b = pred == c, gt == c
        s = int(a.sum()) + int(b.sum())
        out.append(1.0 if s == 0 else 2.0 * int((a & b).sum()) / s)
    return out


def _eval_one(args):
    import nibabel as nib

    cid, p = args
    pi, gi = nib.load(str(p)), nib.load(str(label_path(cid)))
    pr, gt = np.asarray(pi.dataobj).astype(np.int16), np.asarray(gi.dataobj).astype(np.int16)
    if pr.shape != gt.shape or not np.allclose(pi.affine, gi.affine, atol=1e-3):
        raise ValueError(f"{cid}: prediction geometry differs from label ({pr.shape} vs {gt.shape})")
    pr[(pr == 14) | (pr == 15)] = 0  # unmapped AMOS classes -> background
    return class_dice(pr, gt)


def methods():
    out = {}
    for h in HEAVIES:
        for m, sub in (("triage", "pred_triage"), ("tta1_s0.5", "pred_tta1_s0.5"), ("tta0_s0.5", "pred_tta0_s0.5")):
            out[f"{h}/{m}"] = heavy_dir(h) / sub
    return out


def evaluate():
    import csv
    from concurrent.futures import ProcessPoolExecutor

    from scout.io import read_jsonl

    names = ["spleen", "right_kidney", "left_kidney", "gallbladder", "esophagus", "liver", "stomach", "aorta", "ivc", "pancreas", "right_adrenal",
             "left_adrenal", "duodenum"]
    rows = []
    for key, d in methods().items():
        heavy, m = key.split("/")
        cases = [c for c in ORDER if (d / f"{c}.nii.gz").exists()]
        if not cases:
            continue
        with ProcessPoolExecutor(6) as ex:
            dices = list(ex.map(_eval_one, [(c, d / f"{c}.nii.gz") for c in cases]))
        wins = {}
        wf = heavy_dir(heavy) / "test_rows_windows.jsonl"
        if wf.exists():
            wins = {w["case"]: w for w in read_jsonl(wf) if "case" in w}
        tim = {}
        tf = heavy_dir(heavy) / "timing.jsonl"
        if tf.exists():
            for r in read_jsonl(tf):
                tim[(r["method"], r["case"])] = r["seconds"]
        for c, dc in zip(cases, dices):
            w = wins.get(c, {})
            if m == "triage":
                passes = w.get("saved_passes")
                sec = tim.get(("triage", c))
                sec = None if sec is None else sec + meta(c)["scout_s"]
            elif m == "tta1_s0.5":
                passes, sec = w.get("default_passes"), tim.get(("tta1_s0.5", c))
            else:
                passes, sec = w.get("no_mirror_passes"), tim.get(("tta0_s0.5", c))
            rows.append({"case": c, "heavy": heavy, "method": m, "mean_dice": float(np.mean(dc)), "passes": passes, "seconds": sec,
                         **{f"dice_{n}": v for n, v in zip(names, dc)}})
    with open(OUT / "per_volume.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    for key in methods():
        heavy, m = key.split("/")
        r = [x for x in rows if x["heavy"] == heavy and x["method"] == m]
        if r:
            log(f"evaluate {key}: {len(r)} cases, mean Dice {np.mean([x['mean_dice'] for x in r]):.4f}")
    return rows


def report():
    import csv

    from triage.test import bootstrap, holm

    rows = list(csv.DictReader(open(OUT / "per_volume.csv")))
    by = {}
    for r in rows:
        by.setdefault((r["heavy"], r["method"]), {})[r["case"]] = r
    res, ps = {}, []
    for h in HEAVIES:
        a, b = by.get((h, "triage"), {}), by.get((h, "tta1_s0.5"), {})
        cases = [c for c in ORDER if c in a and c in b]
        if not cases:
            continue
        x = np.array([float(a[c]["mean_dice"]) - float(b[c]["mean_dice"]) for c in cases])
        lo, hi, p = bootstrap(x, 5000, 0, 0.005)
        num = lambda d, k: [float(d[c][k]) for c in cases if d[c][k] not in ("", "None")]
        st, sh = num(a, "seconds"), num(b, "seconds")
        e = {"cases": len(cases), "case_ids": cases, "triage_dice": float(np.mean([float(a[c]["mean_dice"]) for c in cases])),
             "heavy_tta_dice": float(np.mean([float(b[c]["mean_dice"]) for c in cases])), "mean_diff": float(x.mean()), "ci95": [lo, hi],
             "p_one_sided": p, "median_diff": float(np.median(x)), "triage_passes_mean": float(np.mean(num(a, "passes"))),
             "heavy_tta_passes_mean": float(np.mean(num(b, "passes"))),
             "triage_seconds_median": float(np.median(st)) if st else None, "heavy_tta_seconds_median": float(np.median(sh)) if sh else None,
             "seconds_cases": [len(st), len(sh)]}
        e["passes_ratio"] = e["heavy_tta_passes_mean"] / e["triage_passes_mean"]
        e["seconds_median_ratio_heavy_over_triage"] = (e["heavy_tta_seconds_median"] / e["triage_seconds_median"]) if st and sh else None
        c0 = by.get((h, "tta0_s0.5"), {})
        cc = [c for c in cases if c in c0]
        if cc:
            e["heavy_nomirror"] = {"cases": len(cc), "dice": float(np.mean([float(c0[c]["mean_dice"]) for c in cc])),
                                   "triage_minus_nomirror": float(np.mean([float(a[c]["mean_dice"]) - float(c0[c]["mean_dice"]) for c in cc]))}
        res[h] = e
        ps.append(p)
    for h, q in zip(res, holm(ps)):
        res[h]["p_holm"] = q
        res[h]["H1_ext_pass"] = bool(q < 0.025)
    out = {"dataset": "FLARE22 labelled (50)", "plan": "results/external/flare22/PLAN.md", "plan_sha256": (OUT / "PLAN.sha256").read_text().split()[0],
           "endpoint": "per-volume mean Dice over 13 mapped classes", "margin": 0.005, "bootstrap": 5000, "seed": 0, "alpha": 0.025, "holm_over": list(res),
           "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "heavies": res}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    for h, e in res.items():
        log(f"report {h}: n {e['cases']} TRIAGE {e['triage_dice']:.4f} vs heavy TTA {e['heavy_tta_dice']:.4f}, diff {e['mean_diff']*100:+.2f} pts "
            f"[{e['ci95'][0]*100:+.2f}, {e['ci95'][1]*100:+.2f}], p {e['p_one_sided']:.4f}, Holm {e['p_holm']:.4f} -> {'PASS' if e['H1_ext_pass'] else 'FAIL'}; "
            f"median {e['median_diff']*100:+.2f}; passes {e['triage_passes_mean']:.1f} vs {e['heavy_tta_passes_mean']:.0f}; "
            f"s {e['triage_seconds_median']} vs {e['heavy_tta_seconds_median']}")
    return out


def timing(heavy, n=None, methods_=("triage", "tta1_s0.5")):
    """Seconds per volume with the project's timing runners (in memory, 1 warm-up, 1 repeat), GPU 0 (shared)."""
    from triage.envs import env_python
    from triage import config as T

    from triage.test12 import check12

    cfg = T.load(DS)
    h = cfg.triage.heavies[heavy]
    d = heavy_dir(heavy)
    ids = [c for c in ORDER[: int(n) if n else None]]
    spec = json.loads((d / "test_spec.json").read_text())
    _, sel = check12(DS, heavy)
    job = {"fold": int(h.fold), "selected": sel, "floors": spec["floors"], "pool": spec["pool"], "router": spec["router"], "ds": DS, "step": spec["step"],
           "k_max": spec["k_max"], "reserve_gb": spec["reserve_gb"], "cases": spec["cases"]}
    job_nn = {"cases": {c["case"]: {"images": c["images"]} for c in spec["cases"]}}
    (d / "timing_job.json").write_text(json.dumps(job))
    (d / "timing_job_nn.json").write_text(json.dumps(job_nn))
    (d / "timing_cases.json").write_text(json.dumps(ids))
    from triage.heavy.run import heavy_env

    env = heavy_env(DS, heavy, GPU, cfg)
    env["TIMING_GPU_INDEX"] = str(GPU)
    for m in methods_:
        tmp = d / f"timing_{m}.jsonl"
        if tmp.exists():
            tmp.unlink()
        runner = "triage.timing.runners.triage" if m == "triage" else "triage.timing.runners.nnunet"
        cmd = [env_python(h.env), "-I", str(C.ROOT / "scripts" / "ext_launch.py"), runner, "--ds", DS, "--cases", str(d / "timing_cases.json"), "--out", str(tmp),
               "--method", m, "--repeats", "1", "--tta", "1" if m != "tta0_s0.5" else "0", "--step", "0.5", "--model-dir", str(T.heavy_model_dir(DS, heavy, cfg)),
               "--config", str(d / ("timing_job.json" if m == "triage" else "timing_job_nn.json"))]
        log(f"timing {heavy}/{m}: {len(ids)} cases")
        if subprocess.run(cmd, env=env, cwd=str(OUT)).returncode != 0:
            raise RuntimeError(f"timing failed {heavy} {m}")
        with open(d / "timing.jsonl", "a") as f:
            f.write(tmp.read_text())
    log(f"timing {heavy}: done")


if __name__ == "__main__":
    step = sys.argv[1]
    args = sys.argv[2:]
    {"prep": prep, "reorient": reorient, "scout": scout, "run": run, "tta": tta, "evaluate": evaluate, "report": report, "timing": timing}[step](*args)
