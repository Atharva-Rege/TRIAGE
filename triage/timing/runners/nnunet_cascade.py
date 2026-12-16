"""nnU-Net cascade timing (2026-11-10): nnU-Net's own two-stage inference, exactly as its predict entry point does it for
3d_cascade_fullres: the 3d_lowres model predicts the whole scan, and its segmentation (in the original image space) is
passed as the previous-stage input of the 3d_cascade_fullres model. Mirroring as in the Dice run (nnU-Net default, on).
--model-dir: the 3d_lowres trained-model folder; the cascade folder is its sibling."""
import json
import sys
from pathlib import Path

import torch

from triage.timing.common import count_params, runner_args, timed_loop


def main():
    a = runner_args()
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    job = json.load(open(a.config))
    cases = json.load(open(a.cases))
    low_dir = Path(a.model_dir)
    full_dir = low_dir.parent / low_dir.name.replace("3d_lowres", "3d_cascade_fullres")
    if a.dry_run:
        print(f"DRY nnunet cascade runner tta={a.tta} {low_dir} -> {full_dir} on {len(cases)} cases")
        return 0
    mk = lambda d: nnUNetPredictor(tile_step_size=float(a.step), use_gaussian=True, use_mirroring=bool(a.tta), perform_everything_on_device=True,
                                   device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    low, full = mk(low_dir), mk(full_dir)
    low.initialize_from_trained_model_folder(str(low_dir), use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    full.initialize_from_trained_model_folder(str(full_dir), use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    rw = low.plans_manager.image_reader_writer_class()
    items = []
    for cid in cases:
        img, props = rw.read_images(job["cases"][cid]["images"])
        items.append({"case": cid, "img": img, "props": props})

    def fn(it):
        with torch.no_grad():
            prev = low.predict_single_npy_array(it["img"], it["props"], None, None, False)
            return full.predict_single_npy_array(it["img"], it["props"], prev[None].astype("float32"), None, False)  # (1, ...) float32, as nnU-Net's read_seg gives it

    timed_loop(items, fn, a.repeats, a.out, a.method, {"tta": int(a.tta), "step": float(a.step),
                                                       "params": count_params(low.network) + count_params(full.network)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
