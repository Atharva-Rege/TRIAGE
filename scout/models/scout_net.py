import torch
import torch.nn as nn

from scout.models.tri_mamba import TriOrientationBlock, make_mixer


def conv_norm_act(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv3d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
        nn.InstanceNorm3d(cout, affine=True),
        nn.LeakyReLU(0.01, inplace=True),
    )


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.a = conv_norm_act(cin, cout, 3, stride)
        self.b = conv_norm_act(cout, cout, 3, 1)

    def forward(self, x):
        return self.b(self.a(x))


class ResBottleneck(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(dim, width, 1, bias=False),
            nn.InstanceNorm3d(width, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.InstanceNorm3d(width, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(width, dim, 1, bias=False),
            nn.InstanceNorm3d(dim, affine=True),
        )
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))


class GlobalStage(nn.Module):
    def __init__(self, cin, cout, blocks=2, kind="mamba", conv_width=None, mixer_factory=None):
        super().__init__()
        self.down = conv_norm_act(cin, cout, 3, 2)
        if kind == "mamba":
            mk = (lambda: None) if mixer_factory is None else (lambda: mixer_factory(cout))
            self.blocks = nn.Sequential(*[TriOrientationBlock(cout, mixer=mk()) for _ in range(blocks)])
        else:
            self.blocks = nn.Sequential(*[ResBottleneck(cout, conv_width[cout]) for _ in range(blocks)])

    def forward(self, x):
        return self.blocks(self.down(x))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, stride=2, bias=False)
        self.conv = ConvBlock(cout + cskip, cout)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], 1))


class ScoutNet(nn.Module):
    def __init__(self, in_ch, out_ch, widths=(16, 32, 64, 128, 256), kind="mamba", conv_width=None, g_dim=32, mixer_factory=None):
        super().__init__()
        w0, w1, w2, w3, w4 = widths
        self.kind = kind
        self.stem = ConvBlock(in_ch, w0)
        self.e1 = ConvBlock(w0, w1, stride=2)
        self.e2 = ConvBlock(w1, w2, stride=2)
        self.e3 = GlobalStage(w2, w3, 2, kind, conv_width, mixer_factory)
        self.e4 = GlobalStage(w3, w4, 2, kind, conv_width, mixer_factory)
        self.d3 = Up(w4, w3, w3)
        self.d2 = Up(w3, w2, w2)
        self.d1 = Up(w2, w1, w1)
        self.d0 = Up(w1, w0, w0)
        self.head = nn.Conv3d(w0, out_ch, 1)
        self.ds40 = nn.Conv3d(w2, out_ch, 1)
        self.ds80 = nn.Conv3d(w1, out_ch, 1)
        self.g_head = nn.Conv3d(w1, g_dim, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        u3 = self.d3(s4, s3)
        u2 = self.d2(u3, s2)
        u1 = self.d1(u2, s1)
        u0 = self.d0(u1, s0)
        return {"logits": self.head(u0), "ds80": self.ds80(u1), "ds40": self.ds40(u2), "g": self.g_head(u1)}


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def no_decay_names(model):
    out = set()
    for n, p in model.named_parameters():
        base = n.split(".")[-1]
        if base in ("A_log", "D", "dt_bias", "bias") or "norm" in n or p.ndim <= 1:
            out.add(n)
    return out


def param_groups(model, wd):
    nd = no_decay_names(model)
    dec = [p for n, p in model.named_parameters() if n not in nd]
    nodec = [p for n, p in model.named_parameters() if n in nd]
    return [{"params": dec, "weight_decay": wd}, {"params": nodec, "weight_decay": 0.0}]


def build_scout(cfg, kind=None):
    kind = kind or cfg.scout.get("arch", "mamba")
    if kind == "conv":
        from scout.models.conv_scout import build_conv_scout

        return build_conv_scout(int(cfg.scout.in_channels), int(cfg.scout.out_channels))
    mult = float(kind[len("mamba_w"):]) if kind.startswith("mamba_w") else 1.0
    widths = tuple(int(w * mult) for w in (16, 32, 64, 128, 256))
    mf = None if mult == 1.0 else (lambda d: make_mixer(d, 64, int(32 * mult), 2, 4))
    return ScoutNet(int(cfg.scout.in_channels), int(cfg.scout.out_channels), widths=widths, kind="mamba", mixer_factory=mf)
