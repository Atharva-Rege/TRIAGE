import numpy as np
import torch
import torch.nn.functional as F

from scout import config as C
from scout.data.preprocess import load_pre
from scout.data.splits import load_splits
from scout.io import save_npz, write_json
from scout.models.scout_net import build_scout
from scout.timing import stage_guard, write_done


def load_scout(ds, cfg, variant, device):
    vp = C.variant_paths(ds, variant)
    model = build_scout(cfg, variant)
    sd = torch.load(vp["scout"] / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict_scout(ds, variant="mamba", device="cuda", force=False, splits=("train", "val", "test"), log=print):
    cfg = C.load(ds)
    vp = C.variant_paths(ds, variant)
    out = vp["scout_pred"]
    split = load_splits(ds, cfg)
    ids = [c for s in splits for c in split[s]]
    stage_cfg = {"stage": "predict_scout", "variant": variant, "ids": ids}
    if stage_guard(out, stage_cfg, force, log):
        return
    model = load_scout(ds, cfg, variant, device)
    for i, cid in enumerate(ids):
        p = out / f"{cid}.npz"
        if p.exists() and not force:
            continue
        img, _ = load_pre(cfg, cid)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32))[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        save_npz(p, logits=o["logits"][0].float().cpu().numpy().astype(np.float16), g=o["g"][0].float().cpu().numpy().astype(np.float16))
        if (i + 1) % 50 == 0:
            log(f"scout predictions {i + 1}/{len(ids)}")
    write_done(out, stage_cfg)


def load_scout_pred(ds, variant, cid):
    z = np.load(C.variant_paths(ds, variant)["scout_pred"] / f"{cid}.npz")
    return torch.from_numpy(z["logits"].astype(np.float32)), torch.from_numpy(z["g"].astype(np.float32))


def calibrate_temperature(ds, variant="mamba", device="cuda", force=False, log=print):
    cfg = C.load(ds)
    vp = C.variant_paths(ds, variant)
    out = vp["temperature"]
    stage_cfg = {"stage": "temperature", "variant": variant}
    if stage_guard(out, stage_cfg, force, log):
        return
    predict_scout(ds, variant, device, False, log=log)
    split = load_splits(ds, cfg)
    multilabel = ds == "brats"
    gen = torch.Generator().manual_seed(0)
    L, Y = [], []
    for cid in split["val"]:
        logits, _ = load_scout_pred(ds, variant, cid)
        _, lab = load_pre(cfg, cid)
        lab = torch.from_numpy(np.asarray(lab, dtype=np.float32) / 255.0)
        k = logits.shape[0]
        lf = logits.reshape(k, -1)
        yf = lab.reshape(k, -1)
        n = lf.shape[1]
        sel = torch.randint(0, n, (min(200000, n),), generator=gen)
        L.append(lf[:, sel])
        Y.append(yf[:, sel])
    L = torch.cat(L, 1).to(device)
    Y = torch.cat(Y, 1).to(device)
    logt = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")
    bound = float(np.log(20.0))

    def nll():
        opt.zero_grad()
        z = L / logt.clamp(-bound, bound).exp()
        if multilabel:
            loss = F.binary_cross_entropy_with_logits(z, (Y > 0.5).float())
        else:
            loss = F.cross_entropy(z.T, Y.argmax(0))
        loss.backward()
        return loss

    before = float(nll().item())
    opt.step(nll)
    after = float(nll().item())
    T = float(logt.clamp(-bound, bound).exp().item())
    if not (np.isfinite(T) and np.isfinite(after) and after <= before):
        log(f"temperature {ds}/{variant}: fit failed (T={T}, nll {before:.4f} -> {after}), using T=1")
        T, after = 1.0, before
    write_json(out / "temperature.json", {"T": T, "nll_before": before, "nll_after": after})
    log(f"temperature {ds}/{variant}: T={T:.4f} nll {before:.4f} -> {after:.4f}")
    write_done(out, stage_cfg)
