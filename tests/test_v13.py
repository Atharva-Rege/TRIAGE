import itertools
import math

import pytest

torch = pytest.importorskip("torch")  # the tests need PyTorch (CPU is enough except for tests marked cuda)
import torch  # noqa: E402

from triage.fuse import Blend
from triage.heavy.v13 import Greedy, LogitBlend


def steps(n, p):
    k = int(math.ceil((n - p) / (p * 0.5))) + 1
    a = (n - p) / (k - 1)
    return [int(round(a * i)) for i in range(k)]


def setup():
    torch.manual_seed(0)
    patch, shape = (16, 24, 20), (40, 50, 44)
    grid = list(itertools.product(*[steps(n, p) for n, p in zip(shape, patch)]))
    z = [torch.linspace(-1, 1, p) for p in patch]
    g = torch.exp(-0.5 * (z[0][:, None, None] ** 2 + z[1][None, :, None] ** 2 + z[2][None, None, :] ** 2) / 0.25 ** 2)
    return patch, shape, grid, g / g.max()


def test_full_grid_equals_heavy():
    patch, shape, grid, g = setup()
    b1, b0 = LogitBlend(4, shape, "cpu"), Blend(4, shape, "cpu", torch.float32)
    for st in grid:
        lg = torch.randn(4, *patch)
        b1.add(st, lg, g)
        b0.add(st, lg, g * 10)
    p = torch.full((4,) + shape, 0.25)
    sl = tuple(slice(0, n) for n in shape)
    q = torch.stack([b1.channel(c, p[c], 0.0, False, sl) for c in range(4)])
    assert float((q - torch.softmax(b0.mean(), 0)).abs().max()) < 1e-5


def test_no_window_gives_scout():
    _, shape, _, _ = setup()
    b = LogitBlend(3, shape, "cpu")
    p = torch.rand((3,) + shape)
    sl = tuple(slice(0, n) for n in shape)
    assert torch.allclose(b.channel(1, p[1], 0.0, False, sl), p[1])
    assert torch.allclose(b.channel(1, p[1], 0.5, False, sl), p[1])


def test_greedy_prefix_and_stop():
    _, shape, grid, g = setup()
    f = torch.zeros(shape)
    f[10:14, 30:34, 8:12] = 1.0
    s_all, g_all = Greedy(f, grid, g, 2).order(12)
    assert all(a >= b - 1e-9 for a, b in zip(g_all, g_all[1:]))
    lam = g_all[3]
    s_lam, _ = Greedy(f, grid, g, 2).order(12, lam)
    assert s_lam == s_all[: len(s_lam)] and len(s_lam) >= 4
    assert set(s_all) <= set(grid)
