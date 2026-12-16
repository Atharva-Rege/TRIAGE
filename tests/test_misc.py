import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # the tests need PyTorch (CPU is enough except for tests marked cuda)
pytest.importorskip("nibabel")
import torch  # noqa: E402

from scout import config as C
from scout.data.splits import check_disjoint, make_split_lists
from scout.eval.metrics import case_metrics
from scout.grids import Grid, resample
from scout.readout import brats_labels

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_grid_roundtrip_indices():
    g = Grid.scout([3, 10, 20], [103, 250, 300], 160)
    idx = np.array([[0.0, 0.0, 0.0], [159.0, 80.5, 3.25]])
    assert np.allclose(g.from_native(g.to_native(idx)), idx)
    gate = Grid.gate([3, 10, 20], [103, 250, 300], 64)
    assert gate.shape == (100, 64, 64)
    assert np.allclose(gate.to_native([5, 0, 0])[0], 8.0)
    f = Grid.fusion([3, 10, 20], [103, 250, 301], 2)
    assert f.shape == (100, 120, 141)


def test_grid_resample_linear_exact_and_roundtrip():
    nat = Grid.native((30, 40, 50))
    z, y, x = np.meshgrid(np.arange(30), np.arange(40), np.arange(50), indexing="ij")
    field = torch.from_numpy(0.5 * z + 0.25 * y - 0.1 * x + 3).double()
    sub = Grid.box([2, 3, 4], [28, 37, 46], [13, 17, 21])
    r = resample(field, nat, sub, "linear")
    zz, yy, xx = [sub.axis_coords(a) for a in range(3)]
    ref = 0.5 * zz[:, None, None] + 0.25 * yy[None, :, None] - 0.1 * xx[None, None, :] + 3
    assert np.allclose(r.numpy(), ref)
    lab = torch.randint(0, 5, (30, 40, 50))
    back = resample(resample(lab, nat, nat, "nearest"), nat, nat, "nearest")
    assert torch.equal(back, lab)
    fine = Grid.fusion([0, 0, 0], [30, 40, 50], 1)
    assert torch.equal(resample(lab, nat, fine, "nearest"), lab)


def test_readout_nesting_and_labels():
    wt = torch.tensor([0.9, 0.9, 0.2, 0.9, 0.1])
    tc = torch.tensor([0.1, 0.8, 0.1, 0.9, 0.1])
    et = torch.tensor([0.1, 0.1, 0.9, 0.9, 0.1])
    lab = brats_labels(wt, tc, et)
    assert lab.tolist() == [2, 1, 3, 3, 0]
    wt_r = torch.isin(lab, torch.tensor([1, 2, 3]))
    tc_r = torch.isin(lab, torch.tensor([1, 3]))
    et_r = lab == 3
    assert bool((et_r <= tc_r).all()) and bool((tc_r <= wt_r).all())


def ball(shape, c, r):
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= r * r


def test_metrics_spheres_and_cubes():
    s = (60, 60, 60)
    a = ball(s, (30, 30, 30), 10)
    d, n, h = case_metrics(a, a, (1, 1, 1))
    assert d == 1.0 and n == 1.0 and h == 0.0
    b = ball(s, (30, 30, 33), 10)
    d, n, h = case_metrics(a, b, (1, 1, 1))
    assert 0.7 < d < 0.9 and 2.5 <= h <= 3.5
    c1 = np.zeros(s, bool)
    c1[10:30, 10:30, 10:30] = True
    c2 = np.zeros(s, bool)
    c2[10:30, 10:30, 20:40] = True
    d, n, h = case_metrics(c1, c2, (1, 1, 1))
    assert abs(d - 0.5) < 1e-9
    d, n, h = case_metrics(c1, c2, (1, 1, 2.0))
    assert abs(h - 20.0) < 1e-6
    assert case_metrics(np.zeros(s, bool), np.zeros(s, bool), (1, 1, 1)) == (1.0, 1.0, 0.0)
    d, n, h = case_metrics(c1, np.zeros(s, bool), (1, 1, 1))
    assert d == 0.0 and n == 0.0 and math.isnan(h)


def test_split_determinism_and_disjointness():
    cfg = C.load("brats", smoke=False)
    idx = {"cases": {f"BraTS-GLI-{i:05d}-000": {} for i in range(1251)}}
    a = make_split_lists("brats", idx, cfg)
    b = make_split_lists("brats", idx, cfg)
    assert a == b
    check_disjoint(a)
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (1000, 51, 200)
    cfg_a = C.load("amos", smoke=False)
    idx_a = {"cases": {f"amos_{i:04d}": {"source": "training" if i < 200 else "validation"} for i in range(300)}}
    s = make_split_lists("amos", idx_a, cfg_a)
    check_disjoint(s)
    assert len(s["val"]) == 20 and len(s["test"]) == 100
    saved = C.load("brats").paths["splits"]
    if saved.exists():
        from scout.io import read_json

        check_disjoint(read_json(saved))


def test_tag_parsing():
    for ds in C.DATASETS:
        for t in C.expand_tags(ds, smoke=False):
            assert C.parse_tag(t).tag == t
    s = C.parse_tag("triage_nnunet_3d_fullres_gain_k12")
    assert s.kind == "triage" and s.options == {"heavy": "nnunet_3d_fullres", "router": "gain", "point": "k12"}
    assert C.parse_tag("triage_nnunet_3d_fullres_gain_lamstar").options["point"] == "lamstar"
    assert C.parse_tag("triage_umamba_bot_entropy").options["heavy"] == "umamba_bot"
    k = C.parse_tag("umamba_bot_tta1_s0.5")
    assert k.kind == "knob" and k.options == {"heavy": "umamba_bot", "setting": "tta1_s0.5"}
    assert C.parse_tag("umamba_bot").kind == "baseline"
    with pytest.raises(ValueError):
        C.parse_tag("sched_random_K4_s3")


class LinearMixer(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)

    def forward(self, x):
        return self.lin(x)


def test_tri_orientation_shapes_and_gradients_cpu():
    from scout.models.tri_mamba import TriOrientationBlock, from_sequences, to_sequences

    x = torch.randn(2, 5, 3, 4, 6).permute(0, 2, 3, 4, 1)
    y = from_sequences(to_sequences(x), x.shape)
    assert torch.allclose(y, x)
    blk = TriOrientationBlock(16, mixer=LinearMixer(16))
    t = torch.randn(2, 16, 4, 5, 6, requires_grad=True)
    out = blk(t)
    assert out.shape == t.shape
    out.sum().backward()
    assert t.grad is not None and all(p.grad is not None for p in blk.parameters())


@cuda
@pytest.mark.cuda
def test_tri_orientation_mamba2_cuda():
    from scout.models.tri_mamba import TriOrientationBlock

    blk = TriOrientationBlock(128).cuda()
    t = torch.randn(1, 128, 6, 6, 6, device="cuda", requires_grad=True)
    out = blk(t)
    assert out.shape == t.shape
    out.float().pow(2).mean().backward()
    assert t.grad is not None and torch.isfinite(t.grad).all()


@cuda
@pytest.mark.cuda
def test_conv_scout_param_match():
    from scout.models.conv_scout import build_conv_scout
    from scout.models.scout_net import ScoutNet, count_params

    m = count_params(ScoutNet(4, 3))
    c = count_params(build_conv_scout(4, 3))
    assert abs(m - c) / m < 0.05


@cuda
@pytest.mark.cuda
def test_scout_net_forward_cuda():
    from scout.models.scout_net import ScoutNet

    net = ScoutNet(1, 16).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = net(torch.randn(1, 1, 64, 64, 64, device="cuda"))
    assert o["logits"].shape == (1, 16, 64, 64, 64)
    assert o["ds80"].shape[-1] == 32 and o["ds40"].shape[-1] == 16 and o["g"].shape == (1, 32, 32, 32, 32)
