import math
import time

import numpy as np
import torch

from scout import config as C
from scout.data.augment import augment
from scout.data.loaders import make_loader
from scout.data.splits import load_splits
from scout.io import append_jsonl, write_json
from scout.models.scout_net import build_scout, count_params, param_groups
from scout.timing import stage_guard, write_done
from scout.train.losses import deep_supervision_loss, hard_dice


def lr_at(step, steps_per_epoch, cfg):
    warm = int(cfg.scout.warmup_epochs) * steps_per_epoch
    total = int(cfg.scout.epochs) * steps_per_epoch
    base = float(cfg.scout.lr)
    if step < warm:
        return base * (step + 1) / max(warm, 1)
    t = (step - warm) / max(total - warm, 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def train_log(ds, stage, variant, seconds, extra=None):
    rec = {"stage": stage, "variant": variant, "seconds": seconds, "gpu_hours": seconds / 3600.0, "time": time.time()}
    if extra:
        rec.update(extra)
    append_jsonl(C.paths(ds)["results"] / "_train" / "timings.jsonl", rec)


@torch.no_grad()
def validate(model, loader, multilabel, device):
    model.eval()
    ds = []
    for b in loader:
        img = b["img"].to(device, non_blocking=True)
        lab = b["lab"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img)
        ds.append(hard_dice(out["logits"].float(), lab, multilabel).cpu())
    model.train()
    d = torch.stack(ds).mean(0)
    return float(d.mean()), d.tolist()


def train_scout(ds, variant="mamba", device="cuda", force=False, log=print, train_ids=None, out=None, arch=None, epochs=None):
    cfg = C.load(ds)
    if epochs is not None:
        cfg.scout["epochs"] = int(epochs)
        cfg.scout["warmup_epochs"] = min(int(cfg.scout.warmup_epochs), max(int(epochs) - 1, 0))
        cfg.scout["val_every"] = min(int(cfg.scout.val_every), int(epochs))
    out = out or C.variant_paths(ds, variant)["scout"]
    stage_cfg = {"stage": "train_scout", "variant": variant, "scout": cfg.scout, "smoke": cfg.smoke}
    if train_ids is not None:
        stage_cfg["train_ids"] = list(train_ids)
    if stage_guard(out, stage_cfg, force, log):
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    split = load_splits(ds, cfg)
    if train_ids is not None:
        split = dict(split, train=list(train_ids))
    multilabel = ds == "brats"
    model = build_scout(cfg, arch or variant).to(device)
    log(f"scout {variant} params {count_params(model)}")
    opt = torch.optim.AdamW(param_groups(model, float(cfg.scout.weight_decay)), lr=float(cfg.scout.lr))
    tl = make_loader(cfg, split["train"], ds, train=True, seed=0)
    vl = make_loader(cfg, split["val"], ds, train=False, workers=2)
    spe = max(len(tl), 1)
    start, best, step = 0, -1.0, 0
    last = out / "last.pt"
    elapsed = 0.0
    if last.exists() and not force:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best, step, elapsed = ck["epoch"] + 1, ck["best"], ck["step"], ck.get("elapsed", 0.0)
        log(f"resume from epoch {start}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1234 + start)
    t0 = time.time()
    model.train()
    for epoch in range(start, int(cfg.scout.epochs)):
        losses = []
        for b in tl:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, spe, cfg)
            img = b["img"].to(device, non_blocking=True)
            lab = b["lab"].to(device, non_blocking=True)
            img, lab = augment(img, lab, gen, b["flip"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(img)
            loss = deep_supervision_loss(o, lab, multilabel, cfg.scout.ds_weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step()
            losses.append(float(loss.item()))
            step += 1
        rec = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None, "lr": lr_at(step, spe, cfg)}
        if (epoch + 1) % int(cfg.scout.val_every) == 0 or epoch + 1 == int(cfg.scout.epochs):
            vd, per = validate(model, vl, multilabel, device)
            rec["val_dice"] = vd
            rec["val_per_class"] = per
            if vd > best:
                best = vd
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_dice": vd, "variant": variant}, out / "best.pt")
        append_jsonl(out / "log.jsonl", rec)
        log(f"scout {ds}/{variant} epoch {epoch} {rec}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best": best, "step": step,
                    "elapsed": elapsed + time.time() - t0}, last)
    if not (out / "best.pt").exists():
        torch.save({"model": model.state_dict(), "epoch": int(cfg.scout.epochs) - 1, "val_dice": best, "variant": variant}, out / "best.pt")
    secs = elapsed + time.time() - t0
    train_log(ds, "scout", variant, secs, {"best_val_dice": best})
    write_json(out / "summary.json", {"best_val_dice": best, "params": count_params(model)})
    write_done(out, stage_cfg, {"seconds": secs})
