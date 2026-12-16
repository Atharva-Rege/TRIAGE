import numpy as np
import torch
import torch.nn.functional as F

P_EDGES = (-8.0, -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.2)
D_MM = (2.0, 5.0, 10.0, 20.0, 40.0)
Z_MM = (10.0, 30.0)
SHRINK = 100.0


def table_shape(n_ch):
    return (n_ch, 2, len(P_EDGES) + 1, len(D_MM) + 2, len(Z_MM) + 1)


def scout_spacing(meta):
    return [float(s) * float(m) for s, m in zip(meta["scout_grid"]["step"], meta["spacing"])]


def zdist_mm(meta):
    g = meta["scout_grid"]
    n = int(meta["native_shape"][0])
    x = float(g["origin"][0]) + float(g["step"][0]) * torch.arange(int(g["shape"][0]), dtype=torch.float64)
    d = torch.minimum(x + 0.5, n - 0.5 - x).clamp_min(0.0)
    return (d * float(meta["spacing"][0])).float()


def dilate(x, r):
    for ax, k in enumerate(r):
        if k > 0:
            ks, pad = [1, 1, 1], [0, 0, 0]
            ks[ax], pad[ax] = 2 * k + 1, k
            x = F.max_pool3d(x, tuple(ks), stride=1, padding=tuple(pad))
    return x


def dist_bins(mask, spacing):
    far = len(D_MM) + 1
    x = mask.float()[:, None]
    out = torch.full(mask.shape, far, dtype=torch.long, device=mask.device)
    out[mask] = 0
    prev = [0, 0, 0]
    for k, mm in enumerate(D_MM):
        r = [max(int(round(mm / s)), 0) for s in spacing]
        x = dilate(x, [a - b for a, b in zip(r, prev)])
        prev = r
        out[(x[:, 0] > 0) & (out == far)] = k + 1
    return out


def z_bins(zd, shape):
    z = torch.bucketize(zd.to(torch.float32), torch.tensor(Z_MM, device=zd.device))
    return z.view(1, -1, 1, 1).expand(shape)


def conf_bins(q):
    return torch.bucketize(torch.log10(q.float().clamp_min(1e-12)), torch.tensor(P_EDGES, device=q.device))


def cells_labels(p, spacing, zd):
    lab = p.argmax(0)
    c = p.shape[0]
    onehot = lab[None] == torch.arange(c, device=p.device).view(-1, 1, 1, 1)
    side = torch.zeros(p.shape, dtype=torch.long, device=p.device)
    return lab, side, conf_bins(p), dist_bins(onehot, spacing), z_bins(zd.to(p.device), p.shape)


def cells_regions(p, spacing, zd):
    inside = p > 0.5
    u = torch.minimum(p, 1.0 - p)
    d_in = dist_bins(~inside, spacing)
    d_out = dist_bins(inside, spacing)
    return inside, inside.long(), conf_bins(u), torch.where(inside, d_in, d_out), z_bins(zd.to(p.device), p.shape)


def flat_index(shape, side, cb, db, zb):
    return ((side * shape[2] + cb) * shape[3] + db) * shape[4] + zb


def count_case(p, truth, spacing, zd, regions):
    shape = table_shape(p.shape[0])
    size = int(np.prod(shape[1:]))
    n = torch.zeros(shape, dtype=torch.float64)
    h = torch.zeros(shape, dtype=torch.float64)
    if regions:
        inside, side, cb, db, zb = cells_regions(p, spacing, zd)
        for r in range(p.shape[0]):
            cell = flat_index(shape, side[r], cb[r], db[r], zb[r]).flatten()
            wrong = (inside[r] != truth[r]).flatten().double()
            n[r] = torch.bincount(cell, minlength=size).view(shape[1:]).double()
            h[r] = torch.bincount(cell, weights=wrong, minlength=size).view(shape[1:])
        return n, h
    lab, side, cb, db, zb = cells_labels(p, spacing, zd)
    for b in range(p.shape[0]):
        m = lab != b
        cell = flat_index(shape, side[b][m], cb[b][m], db[b][m], zb[b][m])
        n[b] = torch.bincount(cell, minlength=size).view(shape[1:]).double()
        h[b] = torch.bincount(cell, weights=(truth[m] == b).double(), minlength=size).view(shape[1:])
    return n, h


def finish_table(n, h):
    rate = torch.where(n > 0, h / n.clamp_min(1.0), torch.full_like(h, -1.0))
    mono = torch.cummax(rate, dim=2).values.clamp_min(0.0)
    return torch.stack([torch.where(n > 0, mono * n, torch.zeros_like(n)), n]).float()


def apply_table(q, table, cells, a=SHRINK):
    t = table.to(q.device)
    _, side, cb, db, zb = cells
    ch = torch.arange(q.shape[0], device=q.device).view(-1, 1, 1, 1).expand_as(cb)
    hm, n = t[0][ch, side, cb, db, zb], t[1][ch, side, cb, db, zb]
    return (hm + a * q) / (n + a)


def presence_labels(p, n_pred, floor):
    c = p.shape[0]
    s = p.flatten(1).sum(1)
    eps = torch.where(n_pred == 0, (s / floor).clamp(max=1.0), 1.0 - (n_pred / floor).clamp(max=1.0))
    eps[0] = 0.0
    share = p / s.clamp_min(1e-6).view(-1, 1, 1, 1)
    return (eps.view(-1, 1, 1, 1) * share).sum(0) / (c - 1)


def presence_regions(p, n_pred, floor):
    s = p.flatten(1).sum(1)
    eps = torch.where(n_pred == 0, (s / floor).clamp(max=1.0), 1.0 - (n_pred / floor).clamp(max=1.0))
    share = p / s.clamp_min(1e-6).view(-1, 1, 1, 1)
    return (eps.view(-1, 1, 1, 1) * share).sum(0) / p.shape[0]


def miss_risk(p, table, spacing, zd, floor, regions, presence=True):
    floor = torch.as_tensor(floor, dtype=torch.float32, device=p.device)
    p = p.float()
    if regions:
        n_pred = (p > 0.5).flatten(1).sum(1).float()
        d = 1.0 / (2.0 * torch.maximum(n_pred, floor))
        u = torch.minimum(p, 1.0 - p)
        if table is not None:
            u = apply_table(u, table, cells_regions(p, spacing, zd))
        r = (u * d.view(-1, 1, 1, 1)).sum(0) / p.shape[0]
        return r + presence_regions(p, n_pred, floor) if presence else r
    c = p.shape[0]
    lab = p.argmax(0)
    n_pred = torch.bincount(lab.flatten(), minlength=c).float()
    d = 1.0 / (2.0 * torch.maximum(n_pred, floor))
    d[0] = 0.0
    pt = p if table is None else apply_table(p, table, cells_labels(p, spacing, zd))
    dv = (d[lab][None] + d.view(-1, 1, 1, 1)) * pt
    r = (dv.sum(0) - dv.gather(0, lab[None])[0]) / (c - 1)
    return r + presence_labels(p, n_pred, floor) if presence else r
