import json
import sys
import time

import numpy as np
import torch


def main(ds, cases_path, shm_prefix):
    from scout import config as C
    from scout.data.index import load_index
    from triage.light import load_case_arrays, load_light, prepare

    cfg = C.load(ds)
    idx = load_index(ds, cfg)
    cases = json.load(open(cases_path))
    model, temp, norm = load_light(ds, cfg, "mamba")
    vols = {c: load_case_arrays(idx["cases"][c], ds)[0].data for c in cases}
    with torch.no_grad():
        prepare(vols[cases[0]], ds, cfg, norm, model, temp)
    torch.cuda.synchronize()
    print("ready", flush=True)
    for line in sys.stdin:
        cid = line.strip()
        if cid == "quit" or not cid:
            break
        t0 = time.perf_counter()
        with torch.no_grad():
            P = prepare(vols[cid], ds, cfg, norm, model, temp)["P"]
        out = f"{shm_prefix}_{cid}.npy"
        np.save(out, P.to(torch.float16).cpu().numpy())
        print(f"done {cid} {time.perf_counter() - t0:.4f} {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
