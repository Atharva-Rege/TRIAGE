"""GPU smoke test of triage.infer with the released weights on one case (skipped without CUDA, weights or a case).

  TRIAGE_WEIGHTS=/path/to/hf_weights TRIAGE_SMOKE_CASE=/path/to/amos_0008.nii.gz \\
  TRIAGE_SMOKE_DATASET=amos TRIAGE_SMOKE_HEAVY=nnunet_3d_fullres python -m pytest -q tests/test_infer_gpu.py -s
TRIAGE_SMOKE_CASE: one CT NIfTI, or one BraTS case folder. Optional TRIAGE_SMOKE_REFERENCE: its reference label (prints the Dice;
asserts it is within 0.02 of the paper's value when the case is the paper_test example of configs/release_points.yaml).
The heavy stage runs in TRIAGE_HEAVY_PYTHON or <repo>/envs/<env>/bin/python if set up, else in this python.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nib = pytest.importorskip("nibabel")
import numpy as np  # noqa: E402

from triage import infer as I  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, CASE = os.environ.get("TRIAGE_WEIGHTS"), os.environ.get("TRIAGE_SMOKE_CASE")

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(not (W and CASE), reason="set TRIAGE_WEIGHTS and TRIAGE_SMOKE_CASE")]


def test_infer_one_case(tmp_path):
    ds = os.environ.get("TRIAGE_SMOKE_DATASET", "amos")
    heavy = os.environ.get("TRIAGE_SMOKE_HEAVY", "nnunet_3d_fullres")
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "triage.infer", "--weights", W, "--dataset", ds, "--heavy", heavy, "--input", CASE, "--output", str(out),
           "--device", os.environ.get("TRIAGE_SMOKE_DEVICE", "cuda:0"), "--save-windows"]
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    assert r.returncode == 0
    (cid, images), = I.find_cases(CASE, ds)
    rec = json.loads((out / f"{cid}.json").read_text())
    points = I.load_release_points()
    e = points["pairs"][ds][heavy]
    t = e["paper_test"]
    # operating point = lock = release_points
    assert rec["family"] == e["family"] and rec["operating_point"]["lam"] == e["lam"] and rec["operating_point"]["kappa"] == e["kappa"]
    # loose cost checks against the paper's test run of this configuration
    assert 0 <= rec["windows"] <= rec["n_grid"] and rec["mirrored"] <= rec["windows"]
    assert rec["windows"] <= rec["passes"] <= rec["default_passes"]
    assert rec["passes"] > 0 or t["passes_min"] == 0
    assert rec["passes"] <= 2 * max(t["passes_max"], 1), f"{rec['passes']} passes, paper test range {t['passes_min']}-{t['passes_max']}"
    assert len(rec["window_list"]) == rec["windows"]
    # output geometry and labels
    seg = nib.load(str(out / f"{cid}.nii.gz"))
    ref_img = nib.load(images[0])
    assert seg.shape == ref_img.shape[:3]
    assert np.allclose(seg.affine, ref_img.affine, atol=1e-3)
    lab = np.unique(np.asarray(seg.dataobj))
    n = int(points["datasets"][ds]["n_classes"])
    assert lab.min() >= 0 and lab.max() <= n - 1, f"labels {lab.tolist()} outside 0..{n - 1}"
    print(f"\n{cid}: {rec['windows']} windows, {rec['mirrored']} mirrored, {rec['passes']} passes (heavy TTA {rec['default_passes']}); "
          f"paper test: mean {t['passes_mean']} passes, range {t['passes_min']}-{t['passes_max']}; timings {rec['timings']}")
    ref = os.environ.get("TRIAGE_SMOKE_REFERENCE")
    if ref:
        sys.path.insert(0, str(ROOT / "tools"))
        from compare_seg import seg_dice

        gt = np.asarray(nib.load(ref).dataobj).astype(np.int16)
        d = float(np.mean(seg_dice(np.asarray(seg.dataobj).astype(np.int16), gt, ds == "brats", n)))
        print(f"{cid}: mean Dice {d:.4f} (paper test mean {t['mean_dice']}; example {t['example']})")
        if cid == t["example"]["case"]:
            assert abs(d - t["example"]["dice"]) <= 0.02
            assert abs(rec["windows"] - t["example"]["windows"]) <= max(1, 0.1 * t["example"]["windows"])  # GPU arithmetic may move a tie
