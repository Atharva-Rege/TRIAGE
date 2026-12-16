"""SegResNet (MONAI SegResNetDS) heavy model: reference sliding-window inference (heavy TTA and the cheaper settings).

The network is loaded by ``triage.heavy.monai_heavy``; this module runs MONAI's Gaussian sliding window over whole volumes with
overlap 1 - step and optional eight-fold mirroring, exactly as the heavy-model comparators in the paper. Training is not included:
use the released checkpoint (``<work>/data/monai/results/<dataset>/SegResNet__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth``).
  python -m triage.heavy.segresnet predict --ds amos --split test --setting tta1_s0.5 --out <dir>
  python -m triage.heavy.segresnet default --ds amos     # val + test at heavy TTA, registered as tag `segresnet`
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from scout import config as C
from scout.data.index import load_index
from scout.data.splits import load_splits
from triage.heavy.monai_heavy import RECIPE, MonaiHeavy
from triage.heavy.nibio import NibIO

TRAINER = "SegResNet__nnUNetPlans__3d_fullres"
SETTINGS = {"tta1_s0.5": (1, 0.5), "tta0_s0.5": (0, 0.5), "tta0_s0.75": (0, 0.75), "tta0_s1": (0, 1.0),
            "tta1_s1": (1, 1.0), "tta0_s0.8": (0, 0.8)}


def name(ds):
    return C.load_baselines().nnunet.dataset_names[ds]


def model_dir(ds):
    return C.paths(ds)["monai"] / "results" / name(ds) / TRAINER


def predict(ds, split, setting, out, log=print, checkpoint="checkpoint_final.pth"):
    from monai.inferers import sliding_window_inference

    cfg = C.load(ds)
    idx = load_index(ds, cfg)
    ids = load_splits(ds, cfg)[split]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (out / f"{c}.nii.gz").exists()]
    if not todo:
        log(f"segresnet predict {ds}/{split}/{setting}: present")
        return out
    tta, step = SETTINGS[setting]
    heavy = MonaiHeavy(model_dir(ds), 0, "cuda", checkpoint)
    io = NibIO()
    t_all = time.time()
    times = {}
    for c in todo:
        t0 = time.time()
        img, props = heavy.read(idx["cases"][c]["images"])
        x, props = heavy.preprocess(img, props)
        with torch.inference_mode():
            lg = sliding_window_inference(x[None].to(heavy.device), heavy.patch, 1, heavy.predictor(bool(tta)), overlap=1.0 - step, mode="gaussian",
                                          sigma_scale=0.125)[0]
            seg = heavy.export_gpu(lg, props)
        tmp = out / f".{c}.tmp.nii.gz"
        io.write_seg(seg, tmp, props)
        os.replace(tmp, out / f"{c}.nii.gz")
        times[c] = time.time() - t0
        log(f"segresnet predict {ds}/{split}/{setting}: {c} {times[c]:.1f}s")
        del lg, x
    (out / "_wall.json").write_text(json.dumps({"seconds": time.time() - t_all, "cases": len(todo), "tta": tta, "step": step, "per_case": times}))
    return out


def register(ds, tag, src, setting, log=print):
    from scout.timing import write_done

    d = C.paths(ds)["results"] / tag
    d.mkdir(parents=True, exist_ok=True)
    link = d / "predictions"
    if not link.exists():
        os.symlink(src, link)
    if not (d / "DONE.json").exists():
        write_done(d, {"tag": tag, "heavy": "segresnet", "setting": setting, "recipe": json.loads((model_dir(ds) / RECIPE).read_text())})
        log(f"segresnet: registered {ds}/{tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["predict", "default"])
    ap.add_argument("--ds", default="amos")
    ap.add_argument("--split", default="test")
    ap.add_argument("--setting", default="tta1_s0.5")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "predict":
        predict(a.ds, a.split, a.setting, a.out)
    else:
        predict(a.ds, "val", "tta1_s0.5", model_dir(a.ds) / "fold_0" / "validation")
        src = predict(a.ds, "test", "tta1_s0.5", C.paths(a.ds)["monai"] / "predictions" / a.ds / "test_tta1_s0.5")
        register(a.ds, "segresnet", src, "tta1_s0.5")


if __name__ == "__main__":
    main()
