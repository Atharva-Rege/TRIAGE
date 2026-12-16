import torch
import torch.nn as nn
import torch.nn.functional as F

ORDERS = {
    "axial": (0, 1, 2),
    "coronal": (1, 0, 2),
    "sagittal": (2, 0, 1),
}


def make_mixer(dim, d_state=64, headdim=32, expand=2, d_conv=4):
    from mamba_ssm import Mamba2

    return Mamba2(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim)


def to_sequences(t):
    b, d, h, w, c = t.shape
    seqs = []
    for order in ORDERS.values():
        perm = (0,) + tuple(o + 1 for o in order) + (4,)
        s = t.permute(*perm).reshape(b, d * h * w, c)
        seqs.append(s)
        seqs.append(torch.flip(s, dims=(1,)))
    return torch.cat(seqs, 0)


def from_sequences(y, shape):
    b, d, h, w, c = shape
    chunks = y.split(b, 0)
    acc = None
    for i, order in enumerate(ORDERS.values()):
        dims = [(d, h, w)[o] for o in order]
        perm = (0,) + tuple(o + 1 for o in order) + (4,)
        inv = [0] * 5
        for k, p in enumerate(perm):
            inv[p] = k
        for rev in (False, True):
            s = chunks[2 * i + int(rev)]
            if rev:
                s = torch.flip(s, dims=(1,))
            v = s.reshape(b, dims[0], dims[1], dims[2], c).permute(*inv)
            acc = v if acc is None else acc + v
    return acc / 6.0


class GatedMLP(nn.Module):
    def __init__(self, dim, ratio=2):
        super().__init__()
        hidden = dim * ratio
        self.fc1 = nn.Linear(dim, 2 * hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        a, g = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.gelu(a) * g)


class TriOrientationBlock(nn.Module):
    def __init__(self, dim, d_state=64, headdim=32, expand=2, d_conv=4, mlp_ratio=2, mixer=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = mixer if mixer is not None else make_mixer(dim, d_state, headdim, expand, d_conv)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = GatedMLP(dim, mlp_ratio)

    def forward(self, x):
        t = x.permute(0, 2, 3, 4, 1)
        shape = t.shape
        h = self.norm1(t)
        y = self.mixer(to_sequences(h).contiguous())
        t = t + from_sequences(y, shape).to(t.dtype)
        t = t + self.mlp(self.norm2(t)).to(t.dtype)
        return t.permute(0, 4, 1, 2, 3).contiguous()
