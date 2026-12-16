import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from scout.config import is_ct
from scout.data.preprocess import load_meta, load_pre


class ScoutDataset(Dataset):
    def __init__(self, cfg, ids, ds):
        self.cfg = cfg
        self.ids = list(ids)
        self.ds = ds
        self.metas = {c: load_meta(cfg, c) for c in self.ids}

    def __len__(self):
        return len(self.ids)

    def allowed_flips(self, cid):
        axes = list(self.cfg.scout.flip_axes)
        if is_ct(self.ds):
            lr = int(self.metas[cid]["lr_axis"])
            axes = [a for a in range(3) if a != lr]
        return axes

    def __getitem__(self, i):
        cid = self.ids[i]
        img, lab = load_pre(self.cfg, cid)
        img = torch.from_numpy(np.asarray(img, dtype=np.float32))
        lab = torch.from_numpy(np.asarray(lab, dtype=np.float32) / 255.0)
        return {"img": img, "lab": lab, "case": cid, "flip": self.allowed_flips(cid)}


def collate(batch):
    return {
        "img": torch.stack([b["img"] for b in batch]),
        "lab": torch.stack([b["lab"] for b in batch]),
        "case": [b["case"] for b in batch],
        "flip": [b["flip"] for b in batch],
    }


def make_loader(cfg, ids, ds, train=True, batch_size=None, workers=None, seed=0):
    dset = ScoutDataset(cfg, ids, ds)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dset,
        batch_size=batch_size or (int(cfg.scout.batch_size) if train else 1),
        shuffle=train,
        drop_last=train and len(dset) >= int(cfg.scout.batch_size),
        num_workers=int(cfg.scout.num_workers) if workers is None else workers,
        collate_fn=collate,
        pin_memory=True,
        generator=g,
        persistent_workers=False,
    )
