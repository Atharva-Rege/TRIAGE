import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

MAMBA = ("Mamba", "Mamba2")
CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
TCONV = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)


def mamba_flops(m, x):
    L = x.numel() // x.shape[-1]
    f = 0
    for c in m.modules():
        if isinstance(c, nn.Linear):
            f += 2 * L * c.in_features * c.out_features
        elif isinstance(c, nn.Conv1d):
            f += 2 * L * c.out_channels * math.prod(c.kernel_size) * (c.in_channels // c.groups)
    scan = 6 * L * int(getattr(m, "d_inner", 0)) * int(getattr(m, "d_state", 0))
    return f, scan


def count_flops(model, inp):
    inside = {id(c) for m in model.modules() if type(m).__name__ in MAMBA for c in m.modules() if c is not m}
    tot = {"flops": 0, "scan_est": 0}
    hooks = []

    def hook(m, i, o):
        o = o[0] if isinstance(o, (tuple, list)) else o
        if type(m).__name__ in MAMBA:
            f, s = mamba_flops(m, i[0])
            tot["flops"] += f
            tot["scan_est"] += s
        elif isinstance(m, CONV):
            tot["flops"] += 2 * o.numel() * math.prod(m.kernel_size) * (m.in_channels // m.groups)
        elif isinstance(m, TCONV):
            tot["flops"] += 2 * i[0].numel() * math.prod(m.kernel_size) * (m.out_channels // m.groups)
        elif isinstance(m, nn.Linear):
            tot["flops"] += 2 * o.numel() * m.in_features

    for m in model.modules():
        if id(m) not in inside and (type(m).__name__ in MAMBA or isinstance(m, CONV + TCONV + (nn.Linear,))):
            hooks.append(m.register_forward_hook(hook))
    with torch.inference_mode(), torch.autocast("cuda", enabled=inp.is_cuda):
        model(inp)
    for h in hooks:
        h.remove()
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["heavy", "scout"])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.kind == "heavy":
        from triage.heavy.monai_heavy import load_heavy

        h = load_heavy(a.model_dir, 0, "cuda")
        x = torch.zeros((1, len(h.p.dataset_json["channel_names"]), *h.patch), device="cuda")
        r = count_flops(h.net, x)
        r.update({"params": h.params(), "patch": list(h.patch), "mirror_passes": len(h.flips)})
    else:
        from scout import config as C
        from triage.light import load_light

        cfg = C.load(a.ds)
        model, _, _ = load_light(a.ds, cfg)
        n = int(cfg.grids.scout)
        x = torch.zeros((1, int(cfg.scout.in_channels), n, n, n), device="cuda")
        r = count_flops(model, x)
        r.update({"params": int(sum(p.numel() for p in model.parameters())), "grid": [n, n, n]})
    r["gflops"] = r["flops"] / 1e9
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
