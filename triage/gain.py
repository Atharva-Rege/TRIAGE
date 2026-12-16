import numpy as np
import torch
import torch.nn.functional as F


def region_masks_np(lab):
    return [lab > 0, (lab == 1) | (lab == 3), lab == 3]


def gain_labels(p, phi, floor, n=None):
    c = p.shape[0]
    lab = p.argmax(0)
    if n is None:
        n = torch.bincount(lab.flatten(), minlength=c).float()
    d = 1.0 / (2.0 * torch.maximum(n, floor))
    d[0] = 0.0
    dv = (d[lab][None] + d.view(-1, 1, 1, 1)) * phi.view(-1, 1, 1, 1) * p
    return (dv.sum(0) - dv.gather(0, lab[None])[0]) / (c - 1)


def gain_regions(p, phi, floor, n=None):
    if n is None:
        n = (p > 0.5).flatten(1).sum(1).float()
    d = 1.0 / (2.0 * torch.maximum(n, floor))
    u = torch.minimum(p, 1.0 - p)
    return (u * (phi * d).view(-1, 1, 1, 1)).sum(0) / p.shape[0]


def gain_field(p, ds, phi, floor):
    phi = torch.as_tensor(phi, dtype=p.dtype, device=p.device)
    floor = torch.as_tensor(floor, dtype=p.dtype, device=p.device)
    return gain_regions(p, phi, floor) if ds == "brats" else gain_labels(p, phi, floor)


def entropy_field(p, ds):
    q = p.clamp(1e-6, 1 - 1e-6)
    if ds == "brats":
        return -(q * q.log() + (1 - q) * (1 - q).log()).sum(0)
    return -(q * q.log()).sum(0)


def lc_field(p, ds):
    if ds == "brats":
        return torch.minimum(p, 1.0 - p).sum(0) / p.shape[0]
    return 1.0 - p.max(0).values


def random_field(p):
    g = torch.Generator(device="cpu").manual_seed(int(float(p.double().sum()) * 1000) % (2**31 - 1))
    return torch.rand(p.shape[1:], generator=g, dtype=torch.float64).to(p)


def fg_field(p, ds):
    return p[0].clone() if ds == "brats" else 1.0 - p[0]


def router_field(router, p, ds, phi, floor):
    if router == "gain":
        return gain_field(p, ds, phi, floor)
    if router == "risk":
        return gain_field(p, ds, np.ones(p.shape[0]), floor)
    if router == "entropy":
        return entropy_field(p, ds)
    if router == "fg":
        return fg_field(p, ds)
    if router == "lc":
        return lc_field(p, ds)
    if router == "random":
        return random_field(p)
    raise ValueError(router)


def pool_field(f, q):
    if q == 1:
        return f
    x = f[None, None]
    pad = [(-s) % q for s in f.shape]
    x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]))
    return F.avg_pool3d(x, q, q)[0, 0] * float(q ** 3)


def pool_native(field, scout_space, keep=None):
    idx = [scout_space.native_to_index(a, n) for a, n in enumerate(field.shape)]
    shape = scout_space.pooled_shape()
    valid = idx[0][1][:, None, None] & idx[1][1][None, :, None] & idx[2][1][None, None, :]
    lin = (idx[0][0][:, None, None] * shape[1] + idx[1][0][None, :, None]) * shape[2] + idx[2][0][None, None, :]
    m = valid & (field != 0)
    if keep is not None:
        m &= keep
    out = np.bincount(np.broadcast_to(lin, field.shape)[m], weights=field[m].astype(np.float64), minlength=int(np.prod(shape)))
    return out.reshape(shape)


def delta_table(n, k):
    d = np.zeros(len(n))
    nz = np.asarray(n, dtype=np.float64) > 0
    d[nz] = 1.0 / (2.0 * np.asarray(n, dtype=np.float64)[nz])
    d[0] = 0.0
    return d / k


def oracle_native(gt, light, heavy, ds, n_classes):
    if ds == "brats":
        g = np.zeros(gt.shape, np.float32)
        for rg, rl, rh in zip(region_masks_np(gt), region_masks_np(light), region_masks_np(heavy)):
            n = int(rg.sum())
            d = 1.0 / (2.0 * max(n, 1)) / 3.0
            lw, hw = rl != rg, rh != rg
            g += d * ((lw & ~hw).astype(np.float32) - (~lw & hw).astype(np.float32))
        return g
    n = np.bincount(gt.ravel(), minlength=n_classes)
    d = delta_table(n, n_classes - 1)
    fix = (light != gt) & (heavy == gt)
    brk = (light == gt) & (heavy != gt)
    g = np.zeros(gt.shape, np.float32)
    g[fix] = d[light[fix]] + d[gt[fix]]
    g[brk] -= d[heavy[brk]] + d[gt[brk]]
    return g


def fix_counts(gt, light, heavy, ds, n_classes):
    if ds == "brats":
        out = np.zeros((3, 3), np.int64)
        for i, (rg, rl, rh) in enumerate(zip(region_masks_np(gt), region_masks_np(light), region_masks_np(heavy))):
            lw, hw = rl != rg, rh != rg
            out[i] = [int((lw & ~hw).sum()), int((~lw & hw).sum()), int(lw.sum())]
        return out
    lw = light != gt
    hw = heavy != gt
    a = np.bincount(gt[lw & ~hw], minlength=n_classes)
    b = np.bincount(gt[~lw & hw], minlength=n_classes)
    w = np.bincount(gt[lw], minlength=n_classes)
    return np.stack([a, b, w], 1).astype(np.int64)


def phi_from_counts(counts):
    c = np.asarray(counts, dtype=np.float64)
    return np.clip((c[:, 0] - c[:, 1]) / np.maximum(c[:, 2], 1.0), 0.0, 1.0)


def class_floors(metas, ds, pct):
    vols = []
    for m in metas:
        cv = np.asarray(m["class_voxels"], dtype=np.float64)
        vols.append(cv / float(np.prod(m["scout_grid"]["step"])))
    v = np.stack(vols)
    out = np.ones(v.shape[1])
    for c in range(v.shape[1]):
        x = v[:, c][v[:, c] > 0]
        out[c] = max(float(np.percentile(x, pct)), 1.0) if x.size else 1.0
    if ds != "brats":
        out[0] = 1.0
    return out
