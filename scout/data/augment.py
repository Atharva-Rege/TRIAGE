import math

import torch
import torch.nn.functional as F


def rotation_matrix(ax, ay, az):
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
    return rz @ ry @ rx


def random_affine(img, lab, gen, max_rot=10.0, scale=(0.9, 1.1), shift=0.05, p=0.5):
    b = img.shape[0]
    thetas = []
    for _ in range(b):
        if torch.rand(1, generator=gen).item() > p:
            thetas.append(torch.cat([torch.eye(3), torch.zeros(3, 1)], 1))
            continue
        r = [math.radians((torch.rand(1, generator=gen).item() * 2 - 1) * max_rot) for _ in range(3)]
        s = scale[0] + torch.rand(1, generator=gen).item() * (scale[1] - scale[0])
        t = (torch.rand(3, generator=gen) * 2 - 1) * shift
        m = rotation_matrix(*r) / s
        thetas.append(torch.cat([m, t.view(3, 1)], 1))
    theta = torch.stack(thetas).to(img.device)
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lab = F.grid_sample(lab, grid.to(lab.dtype), mode="bilinear", padding_mode="border", align_corners=False)
    return img, lab


def intensity(img, gen, scale=(0.9, 1.1), shift=0.1, noise=0.1, gamma=(0.7, 1.5), p=0.5):
    b, c = img.shape[:2]
    dev = img.device
    out = []
    for i in range(b):
        x = img[i]
        if torch.rand(1, generator=gen).item() < p:
            s = scale[0] + torch.rand(c, 1, 1, 1, generator=gen) * (scale[1] - scale[0])
            o = (torch.rand(c, 1, 1, 1, generator=gen) * 2 - 1) * shift
            x = x * s.to(dev) + o.to(dev)
        if torch.rand(1, generator=gen).item() < p:
            sd = torch.rand(1, generator=gen).item() * noise
            x = x + torch.randn(x.shape, generator=gen).to(dev) * sd
        if torch.rand(1, generator=gen).item() < p:
            g = gamma[0] + torch.rand(1, generator=gen).item() * (gamma[1] - gamma[0])
            mn = x.amin(dim=(1, 2, 3), keepdim=True)
            mx = x.amax(dim=(1, 2, 3), keepdim=True)
            rng = (mx - mn).clamp_min(1e-6)
            x = ((x - mn) / rng).clamp(0, 1).pow(g) * rng + mn
        out.append(x)
    return torch.stack(out)


def flips(img, lab, gen, allowed_axes):
    out_i, out_l = [], []
    for i in range(img.shape[0]):
        x, y = img[i], lab[i]
        for a in allowed_axes[i]:
            if torch.rand(1, generator=gen).item() < 0.5:
                x = torch.flip(x, dims=(a + 1,))
                y = torch.flip(y, dims=(a + 1,))
        out_i.append(x)
        out_l.append(y)
    return torch.stack(out_i), torch.stack(out_l)


def augment(img, lab, gen, allowed_axes):
    img, lab = random_affine(img, lab, gen)
    img = intensity(img, gen)
    img, lab = flips(img, lab, gen, allowed_axes)
    return img, lab.clamp(0, 1)
