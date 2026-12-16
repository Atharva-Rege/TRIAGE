import json
import sys

import torch

from triage.timing.common import count_params, runner_args, timed_loop


def main():
    a = runner_args()
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    job = json.load(open(a.config))
    cases = json.load(open(a.cases))
    if a.dry_run:
        print(f"DRY nnunet runner {a.method} tta={a.tta} model={a.model_dir} on {len(cases)} cases")
        return 0
    pred = nnUNetPredictor(tile_step_size=float(a.step), use_gaussian=True, use_mirroring=bool(a.tta), perform_everything_on_device=True,
                           device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(a.model_dir, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    rw = pred.plans_manager.image_reader_writer_class()
    items = []
    for cid in cases:
        img, props = rw.read_images(job["cases"][cid]["images"])
        items.append({"case": cid, "img": img, "props": props})

    def fn(it):
        with torch.no_grad():
            return pred.predict_single_npy_array(it["img"], it["props"], None, None, False)

    timed_loop(items, fn, a.repeats, a.out, a.method, {"tta": int(a.tta), "step": float(a.step), "params": count_params(pred.network)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
