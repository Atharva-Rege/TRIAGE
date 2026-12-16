import math

from scout.models.scout_net import ResBottleneck, ScoutNet, count_params
from scout.models.tri_mamba import TriOrientationBlock


def tri_block_params(dim):
    return count_params(TriOrientationBlock(dim))


def solve_width(dim, target):
    a, b, c = 27.0, 2.0 * dim + 4.0, 2.0 * dim - target
    w = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    best = None
    for cand in range(max(1, int(w) - 3), int(w) + 4):
        diff = abs(count_params(ResBottleneck(dim, cand)) - target)
        if best is None or diff < best[0]:
            best = (diff, cand)
    return best[1]


def matched_widths(dims=(128, 256)):
    return {d: solve_width(d, tri_block_params(d)) for d in dims}


def build_conv_scout(in_ch, out_ch):
    return ScoutNet(in_ch, out_ch, kind="conv", conv_width=matched_widths())
