import torch


class Blend:
    def __init__(self, n_cls, shape, device, dtype=torch.float16):
        self.num = torch.zeros((n_cls,) + tuple(shape), device=device, dtype=dtype)
        self.den = torch.zeros(tuple(shape), device=device, dtype=dtype)

    def add(self, start, values, weight):
        sl = tuple(slice(s, s + q) for s, q in zip(start, weight.shape))
        self.num[(slice(None),) + sl] += values.to(self.num) * weight.to(self.num)
        self.den[sl] += weight.to(self.den)

    def mean(self):
        return torch.div(self.num, self.den[None])

    def result(self, p_light, beta):
        b = beta.clamp_min(1e-4).view(-1, 1, 1, 1).to(self.num)
        return (self.num + b * p_light.to(self.num)) / (self.den[None] + b)

    def channel(self, c, p_c, beta, region=None, unity=False):
        sl = (slice(None),) * 3 if region is None else region
        den = self.den[sl].float()
        b = max(float(beta), 1e-4)
        b = b + (1.0 - den).clamp_min(0.0) if unity else b
        return (self.num[c][sl].float() + b * p_c.to(self.num.device, torch.float32)) / (den + b)

    def heavy_label(self, regions, region=None):
        sl = (slice(None),) * 3 if region is None else region
        if regions:
            from triage.loop import region_labels

            return region_labels(torch.stack([self.num[c][sl].float() / self.den[sl].float().clamp_min(1e-6) for c in range(self.num.shape[0])]))
        return self.num[(slice(None),) + sl].argmax(0)


def window_profile(patch, start, shape, taper, device):
    import math

    ws = []
    for p_, s, n in zip(patch, start, shape):
        w = torch.ones(int(p_), dtype=torch.float32)
        m = int(round(taper * p_ / 2))
        if m > 0:
            ramp = 0.5 * (1.0 - torch.cos(math.pi * (torch.arange(m, dtype=torch.float32) + 0.5) / m))
            if s > 0:
                w[:m] = torch.minimum(w[:m], ramp)
            if s + p_ < n:
                w[p_ - m:] = torch.minimum(w[p_ - m:], ramp.flip(0))
        ws.append(w.to(device))
    return ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]


def to_heavy(P, amap, shape, device, slab=8):
    import torch.nn.functional as F

    order = [int(amap[k][0]) for k in range(3)]
    src = P.permute(0, *[j + 1 for j in order]).to(device=device, dtype=torch.float32)[None]
    sizes = src.shape[2:]
    norm = []
    for k in range(3):
        h = torch.arange(int(shape[k]), dtype=torch.float64)
        u = float(amap[k][1]) * h + float(amap[k][2])
        norm.append(((2.0 * u + 1.0) / sizes[k] - 1.0).to(device=device, dtype=torch.float32))
    out = torch.empty((P.shape[0],) + tuple(int(v) for v in shape), dtype=torch.float32, device=device)
    for z0 in range(0, int(shape[0]), slab):
        z = norm[0][z0:z0 + slab]
        gz, gy, gx = torch.meshgrid(z, norm[1], norm[2], indexing="ij")
        grid = torch.stack([gx, gy, gz], -1)[None]
        out[:, z0:z0 + len(z)] = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    return out


def region_masks(lab):
    return [lab > 0, (lab == 1) | (lab == 3), lab == 3]


def seg_dice(seg, gt, regions, n_classes):
    if regions:
        pairs = list(zip(region_masks(seg), region_masks(gt)))
    else:
        pairs = [(seg == c, gt == c) for c in range(1, n_classes)]
    out = []
    for a, b in pairs:
        s = int(a.sum()) + int(b.sum())
        out.append(1.0 if s == 0 else 2.0 * int((a & b).sum()) / s)
    return out
