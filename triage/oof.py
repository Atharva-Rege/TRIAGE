import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from scout import config as C
from scout.data.preprocess import load_pre
from scout.data.splits import load_splits
from scout.io import read_json, save_npy, write_json
from scout.models.scout_net import build_scout
from scout.timing import stage_guard, write_done
from scout.train.train_scout import train_scout

MIN_FOLD_TRAIN = 500
MIN_FOLD_SHARE = 0.8


def oof_paths(ds):
    w = C.work_root()
    return {"probs": w / "data" / "scout" / f"{ds}_oof", "splits": C.ROOT / "splits" / f"{ds}_oof.json", "runs": w / "runs" / f"{ds}_oof"}


def n_folds(n_train):
    if n_train // 2 >= MIN_FOLD_TRAIN:
        return 2
    return int(round(1.0 / (1.0 - MIN_FOLD_SHARE)))


def make_folds(ds, cfg, seed=0, log=print):
    p = oof_paths(ds)["splits"]
    train = sorted(load_splits(ds, cfg)["train"])
    if p.exists():
        f = read_json(p)
        if sorted(sum(f["folds"], [])) != train:
            raise RuntimeError(f"{p} does not cover the current train split")
        return f["folds"]
    rng = random.Random(int(seed))
    ids = list(train)
    rng.shuffle(ids)
    k = n_folds(len(ids))
    folds = [sorted(ids[i::k]) for i in range(k)]
    write_json(p, {"folds": folds, "seed": int(seed)})
    log(f"wrote {p}: {k} folds, sizes {[len(f) for f in folds]}")
    return folds


def fit_temperature(logits_list, labels_list, multilabel, device, n_vox=200000, seed=0):
    gen = torch.Generator().manual_seed(seed)
    L, Y = [], []
    for lg, lab in zip(logits_list, labels_list):
        k = lg.shape[0]
        lf, yf = lg.reshape(k, -1), lab.reshape(k, -1)
        sel = torch.randint(0, lf.shape[1], (min(n_vox, lf.shape[1]),), generator=gen)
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
        loss = F.binary_cross_entropy_with_logits(z, (Y > 0.5).float()) if multilabel else F.cross_entropy(z.T, Y.argmax(0))
        loss.backward()
        return loss

    before = float(nll().item())
    opt.step(nll)
    after = float(nll().item())
    T = float(logt.clamp(-bound, bound).exp().item())
    if not (np.isfinite(T) and np.isfinite(after) and after <= before):
        T, after = 1.0, before
    return T, before, after


@torch.no_grad()
def predict_fold(cfg, ckpt, ids, device):
    model = build_scout(cfg, "mamba")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    model.to(device).eval()
    out = {}
    for cid in ids:
        img, _ = load_pre(cfg, cid)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32))[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        out[cid] = o["logits"][0].float().cpu()
    return out


def run_oof(ds, fold=None, force=False, log=print, device="cuda"):
    cfg = C.load(ds)
    p = oof_paths(ds)
    folds = make_folds(ds, cfg, log=log)
    multilabel = ds == "brats"
    for f in range(len(folds)) if fold is None else [int(fold)]:
        held = folds[f]
        train_ids = sorted(c for g, fl in enumerate(folds) if g != f for c in fl)
        run = p["runs"] / f"fold{f}"
        t0 = time.time()
        train_scout(ds, f"oof{f}", device, force, log, train_ids=train_ids, out=run / "scout", arch="mamba")
        stage_cfg = {"stage": "oof_predict", "fold": f, "held": held}
        if stage_guard(run / "predict", stage_cfg, force, log):
            continue
        logits = predict_fold(cfg, run / "scout" / "best.pt", held, device)
        sub = random.Random(f).sample(held, min(60, len(held)))
        labs = [torch.from_numpy(np.asarray(load_pre(cfg, c)[1], dtype=np.float32) / 255.0) for c in sub]
        T, before, after = fit_temperature([logits[c] for c in sub], labs, multilabel, device, seed=f)
        write_json(run / "temperature.json", {"T": T, "nll_before": before, "nll_after": after, "cases": sub})
        log(f"oof {ds} fold {f}: T={T:.4f} nll {before:.4f} -> {after:.4f} on {len(sub)} held-out cases")
        p["probs"].mkdir(parents=True, exist_ok=True)
        for cid, lg in logits.items():
            z = lg / T
            P = torch.sigmoid(z) if multilabel else torch.softmax(z, 0)
            save_npy(p["probs"] / f"{cid}_P.npy", P.half().numpy())
        write_done(run / "predict", stage_cfg, {"seconds": time.time() - t0})
    missing = [c for fl in folds for c in fl if not (p["probs"] / f"{c}_P.npy").exists()]
    if not missing:
        write_done(p["probs"], {"stage": "oof", "folds": folds})
        log(f"oof {ds}: calibrated out-of-fold probabilities for {sum(len(x) for x in folds)} train cases")
    return missing
