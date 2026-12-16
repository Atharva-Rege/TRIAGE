"""TRIAGE inference on your own NIfTI scans with the released weights, in one command.

  python -m triage.infer --weights hf_weights --dataset amos --heavy nnunet_3d_fullres --input scans/ --output pred/ [--device cuda:0]
  (console script: triage-infer ...)

Steps (the same functions as the paper's test runners; see configs/release_points.yaml for which runner each pair used):
  1. Operating point: configs/release_points.yaml names the lock file of the (dataset, heavy) pair; its "selected" entry gives
     (tau, kappa, beta, lambda) and must agree with the yaml. The lock's SHA-256 checks of fit outputs and PLAN.md are not run
     (they guard the paper's test runs and need files that are not distributed).
  2. Scout stage (this process; needs mamba-ssm >= 2.2 and CUDA): per case the preprocessing of scout.data.preprocess.preprocess_case
     (load_multichannel, crop_box, to_scout_grid with the training-set CT normalisation <weights>/scout/<ds>/norm.json; per-case
     z-score on BraTS), float16 storage as on disk, the scout forward of scout.train.temperature.predict_scout (bf16 autocast),
     float16 logits, probs_from_logits at the fitted temperature, float16 posterior (triage.pipeline.write_light). The case geometry
     ("meta": native_shape, perm, affine, scout_grid) is built exactly as preprocess_case does.
  3. Heavy stage (the heavy model's environment, triage.heavy.infer_worker): risk with the training-set class-size floors of
     configs/release_points.yaml, greedy window selection at the locked price, identity pass per window, mirrored passes where
     kappa * G_w >= 7 * lambda, fusion with the scout posterior (weight beta), export with the heavy model's own resampling and writer.
Outputs: <output>/<case>.nii.gz (input geometry) and <output>/<case>.json (operating point, windows, mirrored, passes, timings).

Inputs: CT datasets take one NIfTI per case (a file, or a folder of files; a trailing _0000 is dropped from the case id). BraTS takes
one folder per case (or a folder of such folders) with the four sequences t1c, t1n, t2f, t2w, named <case>-t1c.nii.gz ... (BraTS 2023)
or <case>_0000.nii.gz ... _0003.nii.gz in the order T1C, T1N (native T1), T2F (FLAIR), T2W; co-registered and skull-stripped as BraTS.
Assumptions: the scan resembles the training data (modality, field of view, orientation as stored: the scout reads the voxel array
as stored, so a scan stored with axes flipped relative to the training data degrades the scout, not the heavy model's own reading);
TRIAGE on a different scanner or protocol was only tested in the paper's transfer tests.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_POINTS = ROOT / "configs" / "release_points.yaml"
DATASETS = ("amos", "brats", "kits", "pancreas", "totalseg", "liver")
CT_DATASETS = ("amos", "kits", "pancreas", "totalseg", "liver")
HEAVIES = ("nnunet_3d_fullres", "umamba_bot")
BRATS_MODALITIES = ("t1c", "t1n", "t2f", "t2w")  # = configs/brats.yaml channels = nnU-Net channels 0..3 (T1C, T1, T2F, T2W)
POINT_KEYS = ("kappa", "beta", "lam", "lam_i")
NII = (".nii.gz", ".nii")


# ----------------------------------------------------------------------------------------------------------------- CLI and config

def build_parser():
    ap = argparse.ArgumentParser(prog="triage-infer", description="TRIAGE inference with the released weights (see the module docstring).")
    ap.add_argument("--weights", help="weights folder (Hugging Face layout: scout/<ds>/, locks/, heavy/<ds>/<heavy>/)")
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--heavy", choices=HEAVIES)
    ap.add_argument("--input", help="NIfTI file or folder (BraTS: case folder with t1c/t1n/t2f/t2w, or a folder of case folders)")
    ap.add_argument("--output", help="output folder: <case>.nii.gz and <case>.json")
    ap.add_argument("--device", default="cuda:0", help="CUDA device for scout and heavy model (default cuda:0)")
    ap.add_argument("--no-mirroring-override", action="store_true",
                    help="deviate from the locked point: never buy mirrored passes (kappa = 0); recorded in the JSON")
    ap.add_argument("--save-windows", action="store_true", help="also list every selected window (start, end, gain, mirrored) in the JSON")
    ap.add_argument("--heavy-python", help="python of the heavy model's environment (default: $TRIAGE_HEAVY_PYTHON, else <repo>/envs/<env>/bin/python "
                                           "if it exists, else this python)")
    ap.add_argument("--scout-python", help="python with mamba-ssm >= 2.2 for the scout (default: this python)")
    ap.add_argument("--keep-work", action="store_true", help="keep <output>/.triage_work (scout posteriors and geometry)")
    ap.add_argument("--stage", choices=("scout", "heavy"), help=argparse.SUPPRESS)
    ap.add_argument("--spec", help=argparse.SUPPRESS)
    return ap


def parse_args(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.stage:
        if not a.spec:
            ap.error("--stage needs --spec")
        return a
    missing = [n for n in ("weights", "dataset", "heavy", "input", "output") if getattr(a, n) is None]
    if missing:
        ap.error("the following arguments are required: " + ", ".join("--" + m for m in missing))
    if not (a.device == "cuda" or a.device.startswith("cuda:")):
        ap.error("--device must be a CUDA device (cuda or cuda:<index>); the scout's Mamba-2 kernels and the heavy stage need a GPU")
    return a


def load_release_points(path=RELEASE_POINTS):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def release_entry(points, ds, heavy):
    try:
        return points["pairs"][ds][heavy]
    except KeyError as e:
        raise KeyError(f"no released operating point for {ds}/{heavy} in {RELEASE_POINTS.name}") from e


def read_lock(path, ds, heavy, entry=None):
    """The locked operating point of (ds, heavy) from a lock file; checked against the release_points entry if given.
    Returns {family, tau, kappa, beta, lam, lam_i}. Hash fields are not checked (see the module docstring)."""
    rec = json.loads(Path(path).read_text())
    try:
        sel = rec["pairs"][ds][heavy]["selected"]
    except KeyError as e:
        raise ValueError(f"{path}: no entry pairs/{ds}/{heavy}/selected") from e
    if sel is None:
        raise ValueError(f"{path}: the lock has no operating point for {ds}/{heavy} (selected: null)")
    family = "heavy_grid" if sel.get("family") == "heavy_grid" else "free"
    op = {"family": family, "tau": float(sel["taper"]) if family == "free" else None, "kappa": float(sel["kappa"]), "beta": float(sel["beta"]),
          "lam": float(sel["lam"]), "lam_i": int(sel["lam_i"])}
    if entry is not None:
        bad = [k for k in ("family", "tau") + POINT_KEYS if entry.get(k) != op[k]]
        if bad:
            raise ValueError(f"{path}: {ds}/{heavy} lock and {RELEASE_POINTS.name} disagree on {', '.join(bad)}")
    return op


def operating_point(weights, ds, heavy, points=None):
    points = points or load_release_points()
    entry = release_entry(points, ds, heavy)
    op = read_lock(Path(weights) / entry["lock"], ds, heavy, entry)
    return op, entry, points


def triage_constants():
    """Constants of the paper's test runs: configs/triage.yaml (free family: triage.test12) and configs/triage_v13.yaml (heavy grid)."""
    from scout import config as C

    t, v = C.read_yaml("triage.yaml"), C.read_yaml("triage_v13.yaml")
    return {"step": float(t["step"]), "reserve_gb": float(t["heavy"]["reserve_gb"]), "free": {"router": str(t["test"]["router"]), "pool": int(t["sim"]["pool"]),
            "k_max": int(t["fit"]["k_max"])}, "heavy_grid": {"router": str(t["run"]["router"]), "k_max": int(v["k_max"]), "stride": int(v["stride"])},
            "heavy_env": {h: str(t["heavies"][h]["env"]) for h in HEAVIES}}


# ----------------------------------------------------------------------------------------------------------------------- inputs

def _strip(name):
    for e in NII:
        if name.lower().endswith(e):
            return name[: -len(e)]
    return None


def _channel(stem):
    """The nnU-Net channel suffix of a file stem (``case_0000`` -> ``0000``), or None."""
    return stem[-4:] if stem and len(stem) > 5 and stem[-5] == "_" and stem[-4:].isdigit() else None


def case_id(path):
    """Case id of an input file: the file name without .nii(.gz) and without a trailing nnU-Net channel suffix _0000."""
    s = _strip(Path(path).name)
    return s[:-5] if _channel(s) == "0000" else s


def brats_files(folder):
    """The four BraTS sequences of a case folder in the scout / nnU-Net channel order, or None."""
    files = [p for p in sorted(Path(folder).iterdir()) if p.is_file() and _strip(p.name)]
    found = []
    for m in BRATS_MODALITIES:
        hit = [p for p in files if _strip(p.name).lower().endswith(("-" + m, "_" + m))]
        found.append(hit[0] if len(hit) == 1 else None)
    if all(found):
        return [str(p) for p in found]
    by_index = []
    for i in range(4):
        hit = [p for p in files if _strip(p.name).endswith(f"_{i:04d}")]
        by_index.append(hit[0] if len(hit) == 1 else None)
    return [str(p) for p in by_index] if all(by_index) else None


def find_cases(inp, ds):
    """[(case id, [image files in channel order])] for an input file or folder."""
    p = Path(inp)
    if not p.exists():
        raise FileNotFoundError(f"input {p} does not exist")
    if ds == "brats":
        if not p.is_dir():
            raise ValueError("BraTS input must be a case folder (t1c, t1n, t2f, t2w) or a folder of case folders")
        own = brats_files(p)
        if own:
            return [(p.name, own)]
        cases = [(d.name, brats_files(d)) for d in sorted(p.iterdir()) if d.is_dir()]
        bad = [n for n, f in cases if f is None]
        if bad:
            raise ValueError(f"BraTS case folders without the four sequences {BRATS_MODALITIES}: {', '.join(bad[:5])}")
        if not cases:
            raise ValueError(f"no BraTS case folders in {p}")
        return cases
    if p.is_file():
        if not _strip(p.name):
            raise ValueError(f"{p} is not a NIfTI file (.nii.gz or .nii)")
        return [(case_id(p), [str(p)])]
    files = [f for f in sorted(p.iterdir()) if f.is_file() and _strip(f.name)]
    stems = {_strip(f.name) for f in files}
    multi = [f.name for f in files if _channel(_strip(f.name)) not in (None, "0000") and _strip(f.name)[:-5] + "_0000" in stems]
    if multi:
        raise ValueError(f"{ds} takes one CT channel per case; found extra channel files such as {multi[0]}")
    cases = [(case_id(f), [str(f)]) for f in files]
    ids = [c for c, _ in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("two input files map to the same case id")
    if not cases:
        raise ValueError(f"no NIfTI files in {p}")
    return cases


def default_heavy_python(heavy, consts=None):
    if os.environ.get("TRIAGE_HEAVY_PYTHON"):
        return os.environ["TRIAGE_HEAVY_PYTHON"]
    env = (consts or triage_constants())["heavy_env"][heavy]
    for cand in (ROOT / "envs" / env / "bin" / "python", ROOT / "envs" / env / "python.exe"):
        if cand.exists():
            return str(cand)
    return sys.executable


def _same_python(py):
    if py is None:
        return True
    try:
        return Path(py).resolve() == Path(sys.executable).resolve()
    except OSError:
        return False


def run_stage(name, spec_path, python=None):
    if _same_python(python):
        (scout_stage if name == "scout" else heavy_stage)(json.loads(Path(spec_path).read_text()))
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    rc = subprocess.run([python, "-m", "triage.infer", "--stage", name, "--spec", str(spec_path)], env=env, cwd=str(ROOT)).returncode
    if rc != 0:
        raise RuntimeError(f"{name} stage failed with exit code {rc} ({python})")


# ------------------------------------------------------------------------------------------------------------------------ stages

def scout_stage(spec):
    """Scout posterior and geometry per case, exactly as scout.data.preprocess.preprocess_case + predict_scout + triage.pipeline.write_light."""
    import numpy as np
    import torch

    from scout import config as C
    from scout.data.preprocess import crop_box, to_scout_grid
    from scout.io import load_multichannel, lr_axis
    from scout.models.scout_net import build_scout
    from scout.readout import probs_from_logits

    ds = spec["ds"]
    dev = torch.device(spec["device"])
    if dev.index is not None:
        torch.cuda.set_device(dev)
    cfg = C.load(ds)
    t0 = time.perf_counter()
    model = build_scout(cfg, "mamba")
    model.load_state_dict(torch.load(spec["scout_ckpt"], map_location="cpu", weights_only=False)["model"])
    model = model.to(dev).eval()
    temp = float(json.loads(Path(spec["temperature"]).read_text())["T"])
    norm = json.loads(Path(spec["norm"]).read_text()) if spec.get("norm") else {"kind": "per_case_zscore"}
    t_load = time.perf_counter() - t0
    n = int(cfg.grids.scout)
    work = Path(spec["work"])
    work.mkdir(parents=True, exist_ok=True)
    for c in spec["cases"]:
        t1 = time.perf_counter()
        vol = load_multichannel(c["images"])
        lo, hi = crop_box(vol.data, ds, cfg)
        img, grid = to_scout_grid(torch.from_numpy(vol.data), lo, hi, n, ds, norm)
        t2 = time.perf_counter()
        x = torch.from_numpy(img.numpy().astype(np.float16).astype(np.float32))[None].to(dev)  # stored as float16 by preprocess_case
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        z = o["logits"][0].float().cpu().numpy().astype(np.float16)  # stored as float16 by predict_scout
        P = probs_from_logits(torch.from_numpy(z.astype(np.float32)), ds, temp).numpy().astype(np.float16)  # as write_light
        torch.cuda.synchronize(dev)
        t3 = time.perf_counter()
        np.save(work / f"{c['case']}_P.npy", P)
        meta = {"case": c["case"], "native_shape": list(vol.shape), "spacing": vol.spacing.tolist(), "perm": [int(v) for v in vol.perm],
                "affine": np.asarray(vol.affine).tolist(), "lr_axis": lr_axis(vol.affine, vol.perm), "crop_lo": lo.tolist(), "crop_hi": hi.tolist(),
                "scout_grid": grid.to_dict()}
        (work / f"{c['case']}_meta.json").write_text(json.dumps(meta))
        try:
            import nibabel as nib

            axcodes = "".join(nib.aff2axcodes(np.asarray(vol.affine)))
        except Exception:
            axcodes = None
        rec = {"case": c["case"], "dataset": ds, "heavy": spec["heavy"], "inputs": c["images"], "input_shape": [int(v) for v in vol.shape],
               "input_axcodes": axcodes, **spec["record"],
               "timings": {"scout_model_load_s": t_load, "scout_preprocess_s": t2 - t1, "scout_forward_s": t3 - t2}}
        Path(c["record"]).write_text(json.dumps(rec, indent=1))
        print(f"scout {c['case']}: shape {list(vol.shape)}, crop {lo.tolist()}-{hi.tolist()}, {t3 - t1:.1f}s", flush=True)


def heavy_stage(spec):
    from triage.heavy.infer_worker import run

    run(spec)


# -------------------------------------------------------------------------------------------------------------------------- main

def plan(a):
    """Everything the two stages need, without importing torch: (scout spec, heavy spec, cases)."""
    w = Path(a.weights).resolve()
    ds, heavy = a.dataset, a.heavy
    op, entry, points = operating_point(w, ds, heavy)
    consts = triage_constants()
    floors = [float(v) for v in points["datasets"][ds]["floors"]]
    deviations = []
    point = dict(op)
    if a.no_mirroring_override and point["kappa"] != 0.0:
        point["kappa"] = 0.0
        deviations.append(f"--no-mirroring-override: kappa {op['kappa']:g} -> 0 (no mirrored passes); not the locked operating point")
    sdir = w / "scout" / ds
    need = [sdir / "best.pt", sdir / "temperature.json", w / "heavy" / ds / heavy / "plans.json", w / "heavy" / ds / heavy / "dataset.json",
            w / "heavy" / ds / heavy / "fold_0" / "checkpoint_final.pth"]
    if ds in CT_DATASETS:
        need.append(sdir / "norm.json")
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        hint = " (norm.json: the CT normalisation of the scout's training set, data/scout/<ds>/norm.json of the training run)" if any(
            m.endswith("norm.json") for m in miss) else ""
        raise FileNotFoundError("missing weight files" + hint + ":\n  " + "\n  ".join(miss))
    cases = find_cases(a.input, ds)
    out = Path(a.output).resolve()
    work = out / ".triage_work"
    record = {"lock": entry["lock"], "family": op["family"], "operating_point": point, "locked_operating_point": op, "deviations": deviations,
              "release_points": str(RELEASE_POINTS.relative_to(ROOT)), "scout_temperature_file": str(sdir / "temperature.json")}
    sc = {"ds": ds, "heavy": heavy, "device": a.device, "scout_ckpt": str(sdir / "best.pt"), "temperature": str(sdir / "temperature.json"),
          "norm": str(sdir / "norm.json") if ds in CT_DATASETS else None, "work": str(work), "record": record,
          "cases": [{"case": c, "images": f, "record": str(out / f"{c}.json")} for c, f in cases]}
    fam = consts[op["family"]]
    hv = {"ds": ds, "heavy": heavy, "family": op["family"], "point": point, "model_dir": str(w / "heavy" / ds / heavy), "fold": 0, "device": a.device,
          "floors": floors, "step": consts["step"], "reserve_gb": consts["reserve_gb"], **fam, "out_dir": str(out), "save_windows": bool(a.save_windows),
          "cases": [{"case": c, "images": f, "light": str(work / f"{c}_P.npy"), "record": str(out / f"{c}.json")} for c, f in cases]}
    return sc, hv, cases, consts


def main(argv=None):
    a = parse_args(argv)
    if a.stage:
        (scout_stage if a.stage == "scout" else heavy_stage)(json.loads(Path(a.spec).read_text()))
        return 0
    t0 = time.perf_counter()
    sc, hv, cases, consts = plan(a)
    out = Path(hv["out_dir"])
    work = Path(sc["work"])
    work.mkdir(parents=True, exist_ok=True)
    op = hv["point"]
    print(f"triage-infer {a.dataset}/{a.heavy}: {len(cases)} case(s), {hv['family']} family, lock {sc['record']['lock']}, tau {op['tau']} "
          f"kappa {op['kappa']:g} beta {op['beta']:g} lambda {op['lam']:.4g}", flush=True)
    for d in sc["record"]["deviations"]:
        print("  deviation: " + d, flush=True)
    sp = work / "scout_spec.json"
    sp.write_text(json.dumps(sc))
    run_stage("scout", sp, a.scout_python)
    for c in hv["cases"]:
        meta = json.loads((work / f"{c['case']}_meta.json").read_text())
        c["meta"] = {k: meta[k] for k in ("native_shape", "perm", "affine", "scout_grid")}  # triage.pipeline.META_KEYS
    hp = work / "heavy_spec.json"
    hp.write_text(json.dumps(hv))
    run_stage("heavy", hp, a.heavy_python or default_heavy_python(a.heavy, consts))
    for c, _ in cases:
        f = out / f"{c}.json"
        rec = json.loads(f.read_text())
        rec["timings"]["command_wall_s_all_cases"] = time.perf_counter() - t0
        f.write_text(json.dumps(rec, indent=1))
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    print(f"triage-infer: {len(cases)} case(s) written to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
