import json
import sys

import torch

from triage.timing.common import count_params, runner_args, timed_loop


def main():
    a = runner_args()
    from scout import config as C
    from scout.data.index import load_index
    from triage.light import load_case_arrays, load_light, prepare, readout

    cfg = C.load(a.ds)
    idx = load_index(a.ds, cfg)
    cases = json.load(open(a.cases))
    variant = a.model_dir or "mamba"
    if a.dry_run:
        print(f"DRY light runner {a.method} variant={variant} on {len(cases)} cases")
        return 0
    model, temp, norm = load_light(a.ds, cfg, variant)
    items = []
    for cid in cases:
        vol, _ = load_case_arrays(idx["cases"][cid], a.ds)
        items.append({"case": cid, "data": vol.data, "shape": list(vol.shape)})

    def fn(it):
        with torch.no_grad():
            prep = prepare(it["data"], a.ds, cfg, norm, model, temp)
            if a.method == "triage_light":
                return prep["P"].cpu().numpy()
            return readout(prep, it["shape"], a.ds).cpu().numpy()

    timed_loop(items, fn, a.repeats, a.out, a.method, {"tta": 0, "step": 0.0, "params": count_params(model)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
