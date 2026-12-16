import math

import numpy as np
import torch
import torch.nn.functional as F

from triage.gain import pool_field
from triage.geometry import ScoutSpace


def tukey(n, taper):
    n = max(int(round(n)), 1)
    w = torch.ones(n, dtype=torch.float64)
    m = int(round(taper * n / 2))
    if m > 0:
        r = torch.arange(m, dtype=torch.float64)
        ramp = 0.5 * (1.0 - torch.cos(math.pi * (r + 0.5) / m))
        w[:m] = torch.minimum(w[:m], ramp)
        w[n - m:] = torch.minimum(w[n - m:], ramp.flip(0))
    return w


def outer3(a, b, c):
    return a[:, None, None] * b[None, :, None] * c[None, None, :]


def scores(field, prof):
    x = field[None, None]
    for axis, k in enumerate(prof):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = k.numel()
        x = F.conv3d(x, k.view(shape).to(x))
    return x[0, 0]


def pad_for(field_shape, sizes, margin):
    lo = [int(m) for m in margin]
    hi = [int(m) + max(0, s - (n + 2 * int(m))) for n, s, m in zip(field_shape, sizes, margin)]
    return lo, hi


def greedy(field, prof, k_max, lam=-math.inf, mask=None):
    sizes = [k.numel() for k in prof]
    resid = field.clone()
    full = outer3(*prof).to(resid)
    s = scores(resid, prof)
    taken = torch.zeros(s.shape, dtype=torch.bool, device=s.device)
    allowed = torch.ones(s.shape, dtype=torch.bool, device=s.device) if mask is None else mask.to(s.device).clone()
    starts, gains = [], []
    for _ in range(int(k_max)):
        cand = s.masked_fill(~allowed | taken, -math.inf)
        v, idx = cand.flatten().max(0)
        v = float(v)
        if not math.isfinite(v) or v < lam:
            break
        c = [int(t) for t in np.unravel_index(int(idx), tuple(s.shape))]
        sl = tuple(slice(ci, ci + sz) for ci, sz in zip(c, sizes))
        resid[sl] = resid[sl] * (1.0 - full)
        taken[tuple(c)] = True
        starts.append(tuple(c))
        gains.append(v)
        lo = [max(0, ci - sz + 1) for ci, sz in zip(c, sizes)]
        hi = [min(s.shape[a] - 1, ci + sz - 1) for a, (ci, sz) in enumerate(zip(c, sizes))]
        sub = resid[lo[0]:hi[0] + sizes[0], lo[1]:hi[1] + sizes[1], lo[2]:hi[2] + sizes[2]]
        s[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = scores(sub, prof)
    return starts, gains


def coverage_value(field, prof, starts):
    sizes = [k.numel() for k in prof]
    full = outer3(*prof).to(field)
    miss = torch.ones_like(field)
    for c in starts:
        sl = tuple(slice(ci, ci + sz) for ci, sz in zip(c, sizes))
        miss[sl] = miss[sl] * (1.0 - full)
    return float((field * (1.0 - miss)).sum())


def dedupe(starts, gains):
    seen, s2, g2 = set(), [], []
    for s, g in zip(starts, gains):
        if s in seen:
            continue
        seen.add(s)
        s2.append(s)
        g2.append(g)
    return s2, g2


class Layout:
    def __init__(self, meta, geom, pool, taper):
        self.geom = geom
        self.pool = pool
        self.space = ScoutSpace(meta, pool)
        self.L = self.space.lengths(geom)
        self.prof = [tukey(v, taper) for v in self.L]
        self.sizes = [k.numel() for k in self.prof]
        self.plo, self.phi = pad_for(self.space.pooled_shape(), self.sizes, [int(round(taper * z / 4)) for z in self.sizes])

    def padded(self, f):
        p, q = self.plo, self.phi
        return F.pad(f.double(), (p[2], q[2], p[1], q[1], p[0], q[0]))

    def field(self, f):
        return self.padded(pool_field(f, self.pool))

    def order(self, field, k_max, lam=-math.inf):
        st, g = greedy(field, self.prof, k_max, lam)
        return dedupe([self.geom.start_for_center(self.space.native_center(x, self.L, self.plo)) for x in st], g)
