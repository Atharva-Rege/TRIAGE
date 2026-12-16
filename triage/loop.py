import numpy as np
import torch

from triage.miss import dilate

def region_labels(p, thr=0.5):
    et = p[2] >= thr
    tc = (p[1] >= thr) | et
    wt = (p[0] >= thr) | tc
    lab = torch.zeros(wt.shape, dtype=torch.long, device=p.device)
    lab[wt] = 2
    lab[tc] = 1
    lab[et] = 3
    return lab


def delta_labels(n, floor):
    d = 1.0 / (2.0 * torch.maximum(n, floor))
    d[0] = 0.0
    mat = (d[:, None] + d[None, :]) / (n.numel() - 1)
    return mat.fill_diagonal_(0.0)


def delta_regions(n, floor):
    d = 1.0 / (2.0 * torch.maximum(n, floor))
    member = torch.tensor([[0, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=d.dtype, device=d.device)
    diff = (member[:, None, :] != member[None, :, :]).to(d.dtype)
    return (diff * d.view(1, 1, -1)).sum(-1) / 3.0


def absent_labels(lab_l, k):
    a = torch.bincount(lab_l.flatten(), minlength=k) == 0
    a[0] = False
    return a


def bbox(mask, pad):
    idx = []
    for a in range(3):
        ax = torch.nonzero(mask.sum(dim=tuple(b for b in range(3) if b != a)) > 0).reshape(-1)
        if ax.numel() == 0:
            return None
        lo = max(int(ax.min()) - pad[a], 0)
        hi = min(int(ax.max()) + 1 + pad[a], mask.shape[a])
        idx.append(slice(lo, hi))
    return tuple(idx)


def components(pair):
    import cc3d

    cc = cc3d.connected_components(pair.cpu().numpy().astype(np.uint32), connectivity=26)
    return torch.from_numpy(cc.astype(np.int64)).to(pair.device)


def price(lab_h, lab_l, trust, dmat, absent, tau, margin, follow=True, band_mode="rim"):
    cov = trust > 0
    reach = margin if band_mode == "rim" else [2 * m for m in margin]
    box = bbox(cov, [m + 1 for m in reach])
    if box is None:
        return []
    lh, ll, t, cv = lab_h[box], lab_l[box], trust[box].float(), cov[box]
    band = (dilate((~cv).float()[None, None], reach)[0, 0] > 0) & cv if follow else torch.zeros_like(cv)
    if band_mode == "core":
        band &= t >= 1.0
    u = 1.0 - t.clamp(max=1.0)
    weak = cv & (lh != ll) & ((u > 0) | band)
    if not bool(weak.any()):
        return []
    k = dmat.shape[0]
    pair = torch.where(weak, ll * k + lh + 1, torch.zeros_like(ll))
    cc = components(pair)
    m = cc > 0
    idx = cc[m] - 1
    n = int(idx.max()) + 1
    w = dmat[ll[m], lh[m]]
    um = u[m]
    bm = band[m].float()
    val = torch.zeros(n, device=t.device, dtype=torch.float64).index_add_(0, idx, (w * um + w * bm / tau).double())
    size = torch.bincount(idx, minlength=n).double()
    ubar = torch.zeros(n, device=t.device, dtype=torch.float64).index_add_(0, idx, um.double()) / size
    votes = torch.zeros((n, k), device=t.device).index_put_((idx, lh[m]), torch.ones_like(um), accumulate=True)
    n_l = torch.bincount(lab_l.flatten(), minlength=k)
    n_lc = torch.bincount(ll[cv], minlength=k)
    n_hc = torch.bincount(lh[cv], minlength=k)
    gone = (n_l > 0) & (n_lc == n_l) & (n_hc == 0)
    gone[0] = False
    lvotes = torch.zeros((n, k), device=t.device).index_put_((idx, ll[m]), torch.ones_like(um), accumulate=True)
    pres = absent[votes.argmax(1)] | gone[lvotes.argmax(1)]
    val = val + pres.double() * ubar / (k - 1)
    om = (um + bm).double()
    off = torch.tensor([s.start for s in box], device=t.device, dtype=torch.float64)
    pos = torch.nonzero(m).double() + off
    num = torch.zeros((n, 3), device=t.device, dtype=torch.float64).index_add_(0, idx, pos * om[:, None])
    den = torch.zeros(n, device=t.device, dtype=torch.float64).index_add_(0, idx, om).clamp_min(1e-9)
    cen = num / den[:, None]
    return [(float(val[i]), [float(x) for x in cen[i]], int(size[i]), bool(pres[i])) for i in range(n)]


def presence(lab_h, lab_l, trust, k, regions, core=0.5):
    lab = torch.where(trust > 0, lab_h, lab_l)
    masks = [lab > 0, (lab == 1) | (lab == 3), lab == 3] if regions else [lab == c for c in range(1, k)]
    out = []
    for m in masks:
        if not bool(m.any()) or float(trust[m].max()) >= core:
            continue
        cc = components(m)
        n = torch.bincount(cc[cc > 0])
        big = int(n.argmax())
        pos = torch.nonzero(cc == big).double().mean(0)
        out.append((1.0 / len(masks), [float(v) for v in pos], int(n[big]), True))
    return out


def overlap(s, t, patch):
    f = 1.0
    for a in range(3):
        f *= max(0, patch[a] - abs(s[a] - t[a])) / patch[a]
    return f


def snap_start(center, patch, shape, snap=8):
    s = []
    for a in range(3):
        x = int(round((center[a] - (patch[a] - 1) / 2) / snap)) * snap
        s.append(min(max(x, 0), max(shape[a] - patch[a], 0)))
    return tuple(s)


def pick(comps, lam, patch, shape, chosen, snap=8):
    out = []
    for v, c, _, _ in sorted(comps, key=lambda t: -t[0]):
        if v < lam:
            break
        s = snap_start(c, patch, shape, snap)
        if s in chosen or s in out or any(overlap(s, t, patch) >= 0.5 for t in out):
            continue
        out.append(s)
    return out
