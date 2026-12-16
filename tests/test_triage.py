import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # the tests need PyTorch (CPU is enough except for tests marked cuda)
pytest.importorskip("nibabel")
import torch  # noqa: E402

from scout.eval.metrics import case_metrics
from triage.gain import fix_counts, gain_labels, gain_regions, oracle_native, phi_from_counts, pool_field
from triage.fuse import Blend, seg_dice, to_heavy, window_profile
from triage.geometry import HeavyGeom, ScoutSpace, axis_map, native_profile, nnunet_axes, sliding_steps
from triage.place import coverage_value, greedy, outer3, scores, tukey
from triage.sim import Confusion, paste_curve


def nnunet_steps(size, patch, step):
    target = patch * step
    n = int(math.ceil((size - patch) / target)) + 1
    if n > 1:
        actual = (size - patch) / (n - 1)
    else:
        actual = 99999999999
    return [int(np.round(actual * i)) for i in range(n)]


def test_sliding_steps_match_nnunet_formula():
    for size, patch in [(146, 128), (225, 64), (636, 192), (636, 160), (160, 160), (300, 112)]:
        for st in (0.5, 0.75, 1.0):
            assert sliding_steps(size, patch, st) == nnunet_steps(size, patch, st)
    assert sliding_steps(100, 128, 0.5) == [0]


def test_nnunet_axes_sitk_and_reorient():
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    assert nnunet_axes((2, 0, 1), aff, "SimpleITKIO") == [(0, False), (2, False), (1, False)]
    aff2 = np.array([[-0.57, 0, 0, 233], [0, 0.57, 0, -373], [0, 0, 5.0, 26.5], [0, 0, 0, 1]])
    assert nnunet_axes((2, 0, 1), aff2, "NibabelIOWithReorient") == [(0, False), (2, True), (1, False)]


def make_geom(flip=False):
    aff = np.diag([-1.0 if flip else 1.0, 1.0, 1.0, 1.0])
    return HeavyGeom([60, 70, 80], (2, 1, 0), aff, "NibabelIOWithReorient" if flip else "SimpleITKIO", [[2, 58], [0, 70], [5, 75]], [56, 70, 70],
                     [2.0, 1.0, 1.0], [1.0, 1.0, 1.0], [40, 32, 32])


def test_geometry_roundtrip_center_to_start():
    for flip in (False, True):
        g = make_geom(flip)
        assert g.heavy == [112, 70, 70]
        for st in g.grid(0.5):
            lo, hi, _ = g.native_box(st)
            c = [(a + b) / 2.0 for a, b in zip(lo, hi)]
            assert g.start_for_center(c) == tuple(st)


def test_geometry_box_lengths_and_border_flags():
    g = make_geom(False)
    st = g.grid(0.5)[0]
    lo, hi, border = g.native_box(st)
    assert all(abs((h - l) - n) < 1e-9 for l, h, n in zip(lo, hi, g.native_lengths()))
    assert all(b[0] for b in border)
    sl, rho = native_profile(g, st, 0.5)
    assert rho.shape == tuple(s.stop - s.start for s in sl)
    assert float(rho.max()) == 1.0 and float(rho.min()) >= 0.0


def test_tukey_shape():
    w = tukey(20, 0.5)
    assert w.numel() == 20 and torch.allclose(w, w.flip(0)) and float(w[5:15].min()) == 1.0 and float(w[0]) < 0.2


def test_scores_match_bruteforce_and_greedy_properties():
    g = torch.Generator().manual_seed(0)
    f = torch.rand(12, 11, 10, generator=g, dtype=torch.float64)
    prof = [tukey(5, 0.5), tukey(4, 0.5), tukey(3, 0.0)]
    s = scores(f, prof)
    full = outer3(*prof)
    i, j, k = 3, 2, 4
    assert abs(float(s[i, j, k]) - float((f[i:i + 5, j:j + 4, k:k + 3] * full).sum())) < 1e-9
    starts, gains = greedy(f, prof, 15)
    assert all(a >= b - 1e-9 for a, b in zip(gains, gains[1:]))
    assert len(set(starts)) == len(starts)
    assert abs(coverage_value(f, prof, starts) - sum(gains)) < 1e-6


def gain_loop(p, phi, floor):
    c = p.shape[0]
    lab = p.argmax(0)
    n = torch.bincount(lab.flatten(), minlength=c).double()
    n = torch.maximum(n, floor)
    out = torch.zeros(p.shape[1:], dtype=torch.float64)
    for idx in np.ndindex(*p.shape[1:]):
        a = int(lab[idx])
        tot = 0.0
        for b in range(c):
            if b == a:
                continue
            d = ((1.0 / (2 * n[a]) if a != 0 else 0.0) + (1.0 / (2 * n[b]) if b != 0 else 0.0)) / (c - 1)
            tot += float(p[(b,) + idx]) * float(phi[b]) * d
        out[idx] = tot
    return out


def test_gain_labels_matches_loop_and_zero_cases():
    g = torch.Generator().manual_seed(1)
    p = torch.softmax(torch.randn(4, 3, 4, 5, generator=g, dtype=torch.float64) * 2, 0)
    phi = torch.tensor([0.5, 1.0, 0.2, 0.8], dtype=torch.float64)
    floor = torch.tensor([1.0, 2.0, 2.0, 2.0], dtype=torch.float64)
    assert torch.allclose(gain_labels(p, phi, floor), gain_loop(p, phi, floor), atol=1e-12)
    oh = torch.nn.functional.one_hot(p.argmax(0), 4).permute(3, 0, 1, 2).double()
    assert float(gain_labels(oh, phi, floor).abs().max()) == 0.0
    assert float(gain_labels(p, torch.zeros(4, dtype=torch.float64), floor).abs().max()) == 0.0
    pr = torch.rand(3, 3, 4, 5, generator=g, dtype=torch.float64)
    assert float(gain_regions((pr > 0.5).double(), torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)).abs().max()) == 0.0


def test_pool_field_sums():
    f = torch.rand(7, 6, 5, dtype=torch.float64)
    assert abs(float(pool_field(f, 2).sum()) - float(f.sum())) < 1e-9


def evaluator_mean_dice(gt, pred, n_classes):
    return float(np.mean([case_metrics(pred == c, gt == c, (1, 1, 1))[0] for c in range(1, n_classes)]))


def test_confusion_matches_evaluator_and_incremental():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 4, (20, 20, 20)).astype(np.uint8)
    pred = rng.integers(0, 4, (20, 20, 20)).astype(np.uint8)
    pred[gt == 0] = 0
    c = Confusion(gt, pred, "amos", 5)
    assert abs(c.dice() - evaluator_mean_dice(gt, pred, 5)) < 1e-12
    sl = (slice(3, 9), slice(0, 20), slice(5, 15))
    new = rng.integers(0, 4, pred[sl].shape).astype(np.uint8)
    c.update(gt[sl], pred[sl], new)
    pred2 = pred.copy()
    pred2[sl] = new
    assert abs(c.dice() - Confusion(gt, pred2, "amos", 5).dice()) < 1e-12
    b = Confusion(gt, pred, "brats", 4)
    ref = np.mean([case_metrics(m(pred), m(gt), (1, 1, 1))[0] for m in (lambda x: x > 0, lambda x: (x == 1) | (x == 3), lambda x: x == 3)])
    assert abs(b.dice() - ref) < 1e-12


def test_full_grid_paste_reproduces_heavy():
    for flip in (False, True):
        g = make_geom(flip)
        rng = np.random.default_rng(2)
        gt = rng.integers(0, 3, tuple(g.native_shape)).astype(np.uint8)
        heavy = gt.copy()
        heavy[rng.random(gt.shape) < 0.05] = 0
        light = np.zeros_like(gt)
        curve = paste_curve(gt, light, heavy, g, g.grid(0.5), 0.5, 0.5, "amos", 3)
        expected = light.copy()
        bb = (slice(2, 58), slice(0, 70), slice(5, 75)) if not flip else (slice(2, 58), slice(0, 70), slice(5, 75))
        expected[bb] = heavy[bb]
        assert abs(curve[-1] - Confusion(gt, expected, "amos", 3).dice()) < 1e-12
        assert curve[0] == Confusion(gt, light, "amos", 3).dice()


def test_oracle_and_fix_counts():
    rng = np.random.default_rng(3)
    gt = rng.integers(0, 3, (10, 10, 10)).astype(np.uint8)
    light = gt.copy()
    light[:5] = 0
    heavy = gt.copy()
    heavy[8:] = 0
    o = oracle_native(gt, light, heavy, "amos", 3)
    assert (o[:5][gt[:5] > 0] > 0).all() and (o[8:][gt[8:] > 0] < 0).all()
    phi = phi_from_counts(fix_counts(gt, light, heavy, "amos", 3))
    assert phi.shape == (3,) and (phi >= 0).all() and (phi <= 1).all()


def test_blend_limits_and_channel():
    torch.manual_seed(0)
    p = torch.rand(3, 6, 7, 8)
    b = Blend(3, (6, 7, 8), "cpu", torch.float32)
    assert torch.allclose(b.result(p, torch.zeros(3)), p, atol=1e-6)
    q = torch.rand(3, 6, 7, 8)
    w = torch.rand(6, 7, 8) + 0.5
    b.add((0, 0, 0), q, w)
    assert torch.allclose(b.result(p, torch.full((3,), 1e-6)), q, atol=1e-3)
    assert torch.allclose(b.mean(), q, atol=1e-6)
    for c in range(3):
        assert torch.allclose(b.channel(c, p[c], 0.3), b.result(p, torch.full((3,), 0.3))[c], atol=1e-6)


def test_window_profile_matches_tukey_and_borders():
    w = window_profile((8, 10, 12), (2, 3, 4), (20, 20, 20), 0.5, "cpu")
    ref = outer3(*[tukey(n, 0.5) for n in (8, 10, 12)]).float()
    assert torch.allclose(w, ref, atol=1e-6)
    e = window_profile((8, 10, 12), (0, 3, 8), (20, 20, 20), 0.5, "cpu")
    assert float(e[0, 5, 6]) == 1.0 and float(e[5, 5, 11]) == 1.0 and float(e[5, 0, 6]) < 1.0


def test_axis_map_and_to_heavy_follow_geometry():
    for flip in (False, True):
        g = make_geom(flip)
        meta = {"scout_grid": {"shape": [16, 18, 20], "origin": [1.3, -0.7, 2.1], "step": [3.5, 4.1, 3.9]}}
        space = ScoutSpace(meta, 1)
        amap = axis_map(g, space)
        for j in range(3):
            k, fl = g.axes[j]
            h = np.arange(g.heavy[k], dtype=np.float64)
            c = (h + 0.5) * g.ratio[k] - 0.5 + g.bbox_lo[k]
            n = g.native_shape[j] - 1 - c if fl else c
            assert int(amap[k][0]) == j
            assert np.allclose(amap[k][1] * h + amap[k][2], (n - space.origin[j]) / space.step[j])
        shape = meta["scout_grid"]["shape"]
        P = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in shape], indexing="ij"))
        out = to_heavy(P, amap, g.heavy, "cpu", slab=5)
        for k in range(3):
            j = int(amap[k][0])
            u = torch.from_numpy(amap[k][1] * np.arange(g.heavy[k]) + amap[k][2]).float().clamp(0, shape[j] - 1)
            view = [1, 1, 1]
            view[k] = -1
            assert torch.allclose(out[j], u.view(view).expand_as(out[j]), atol=1e-3)


def test_seg_dice_labels_and_regions():
    gt = np.array([0, 1, 2, 3, 3, 0])
    assert seg_dice(gt, gt, False, 4) == [1.0, 1.0, 1.0]
    pr = np.array([0, 1, 2, 3, 0, 0])
    assert np.allclose(seg_dice(pr, gt, True, 4), [2 * 3 / 7, 2 * 2 / 5, 2 / 3])



def test_holm_and_knob_tags():
    from triage.knobs import knob_tag
    from triage.test import holm

    assert holm([0.01, 0.04]) == [0.02, 0.04]
    assert holm([0.04, 0.01]) == [0.04, 0.02]
    assert holm([0.03, 0.02]) == [0.04, 0.04]
    assert knob_tag("nnunet_3d_fullres", "tta1_s0.5") == "nnunet_3d_fullres"
    assert knob_tag("umamba_bot", "tta0_s0.5") == "umamba_bot"
    assert knob_tag("umamba_bot", "tta1_s0.5") == "umamba_bot_tta1_s0.5"


def test_dist_bins_match_chebyshev_brute_force():
    from triage.miss import D_MM, dist_bins

    rng = np.random.default_rng(1)
    spacing = [3.0, 1.0, 2.0]
    m = torch.from_numpy(rng.random((1, 9, 21, 13)) < 0.01)
    got = dist_bins(m, spacing)[0].numpy()
    pts = np.argwhere(m[0].numpy())
    for idx in np.ndindex(*m.shape[1:]):
        if m[0][idx]:
            assert got[idx] == 0
            continue
        r = [np.abs(pts[:, a] - idx[a]) for a in range(3)]
        exp = len(D_MM) + 1
        for k, mm in enumerate(D_MM):
            rad = [int(round(mm / s)) for s in spacing]
            if np.any((r[0] <= rad[0]) & (r[1] <= rad[1]) & (r[2] <= rad[2])):
                exp = k + 1
                break
        assert got[idx] == exp


def test_count_and_table_properties():
    from triage.miss import apply_table, cells_labels, count_case, finish_table, table_shape

    rng = np.random.default_rng(2)
    p = torch.softmax(torch.from_numpy(rng.normal(size=(3, 6, 7, 8)) * 3).float(), 0)
    truth = torch.from_numpy(rng.integers(0, 3, (6, 7, 8)))
    zd = torch.linspace(0, 60, 6)
    n, h = count_case(p, truth, [2.0, 2.0, 2.0], zd, False)
    lab, side, cb, db, zb = cells_labels(p, [2.0, 2.0, 2.0], zd)
    shape = table_shape(3)
    n2, h2 = torch.zeros(shape, dtype=torch.float64), torch.zeros(shape, dtype=torch.float64)
    for b in range(3):
        for idx in np.ndindex(6, 7, 8):
            if lab[idx] == b:
                continue
            cell = (b, side[b][idx], cb[b][idx], db[b][idx], zb[b][idx])
            n2[cell] += 1
            h2[cell] += float(truth[idx] == b)
    assert torch.equal(n, n2) and torch.equal(h, h2)
    t = finish_table(n, h)
    rate = torch.where(t[1] > 0, t[0] / t[1].clamp_min(1), torch.zeros_like(t[0]))
    for ch in range(3):
        for s in range(2):
            for d in range(shape[3]):
                for z in range(shape[4]):
                    col = [float(rate[ch, s, c, d, z]) for c in range(shape[2]) if t[1, ch, s, c, d, z] > 0]
                    assert all(a <= b + 1e-6 for a, b in zip(col, col[1:]))
    empty = torch.zeros((2,) + shape)
    q = apply_table(p, empty, cells_labels(p, [2.0, 2.0, 2.0], zd))
    assert torch.allclose(q, p)


def test_miss_risk_without_table_is_v1_risk_and_presence_mass():
    from triage.miss import miss_risk, presence_labels

    rng = np.random.default_rng(3)
    p = torch.softmax(torch.from_numpy(rng.normal(size=(4, 8, 8, 8)) * 2).float(), 0)
    floor = torch.tensor([1.0, 5.0, 5.0, 5.0])
    r1 = miss_risk(p, None, [1, 1, 1], torch.zeros(8), floor, False, presence=False)
    r0 = gain_labels(p, torch.ones(4), floor)
    assert torch.allclose(r1, r0, atol=1e-6)
    big = torch.tensor([1.0, 1.0, 1.0, 1.0])
    n_pred = torch.bincount(p.argmax(0).flatten(), minlength=4).float()
    assert float(presence_labels(p, n_pred, big).sum()) == 0.0
    q = p.clone()
    q[3] = 0.0
    q = q / q.sum(0, keepdim=True)
    q[3] = 1e-3
    n_pred = torch.tensor([float(512), 0.0, 0.0, 0.0])
    s3 = float(q[3].sum())
    floor = torch.tensor([1.0, 1e9, 1e9, s3 / 2])
    m = float(presence_labels(q, n_pred, floor).sum())
    assert abs(m - (1.0 + float(q[1].sum()) / 1e9 + float(q[2].sum()) / 1e9) / 3) < 1e-4


def test_price_follow_band_and_presence():
    from triage.loop import absent_labels, delta_labels, price

    shape = (40, 12, 12)
    trust = torch.zeros(shape)
    trust[:20] = 1.0
    lab_l = torch.zeros(shape, dtype=torch.long)
    lab_h = torch.zeros(shape, dtype=torch.long)
    lab_h[5:20, 5:7, 5:7] = 1
    lab_l[30:40, 0:1, 0:1] = 1
    n = torch.tensor([1e6, 100.0])
    dmat = delta_labels(n, torch.ones(2))
    absent = absent_labels(lab_l, 2)
    comps = price(lab_h, lab_l, trust, dmat, absent, 0.5, [4, 1, 1], True)
    assert len(comps) == 1
    v = comps[0][0]
    band = 4 * 2 * 2
    assert abs(v - band * float(dmat[0, 1]) / 0.5) < 1e-9
    trust2 = trust.clone()
    trust2[:] = 1.0
    assert price(lab_h, lab_l, trust2, dmat, absent, 0.5, [4, 1, 1], True) == []
    lab_l2 = torch.zeros(shape, dtype=torch.long)
    absent2 = absent_labels(lab_l2, 2)
    assert bool(absent2[1])
    trust3 = trust.clone()
    trust3[15:20] = 0.5
    comps = price(lab_h, lab_l2, trust3, dmat, absent2, 0.5, [4, 1, 1], False)
    assert len(comps) == 1 and comps[0][3]
    assert abs(comps[0][0] - (20 * float(dmat[0, 1]) * 0.5 + 0.5 / 1)) < 1e-6


def test_pick_snaps_clips_and_dedupes():
    from triage.loop import pick

    patch = (16, 16, 16)
    shape = (40, 40, 40)
    comps = [(1.0, [3.0, 38.0, 20.0], 10, False), (0.9, [4.0, 37.0, 21.0], 10, False), (0.5, [30.0, 10.0, 10.0], 5, False), (0.01, [20, 20, 20], 1, False)]
    out = pick(comps, 0.1, patch, shape, set())
    assert out[0] == (0, 24, 16)
    assert len(out) == 2 and out[1] == (24, 0, 0)
    assert all(s % 8 == 0 or s == shape[a] - patch[a] for st in out for a, s in enumerate(st))


def test_blend_unity_matches_v1_in_cores_and_scout_outside():
    shape = (10, 10, 10)
    b = Blend(2, shape, "cpu", torch.float32)
    q = torch.rand((2, 6, 6, 6))
    w = torch.ones((6, 6, 6))
    w[0] = 0.3
    b.add((0, 0, 0), q, w)
    p = torch.rand(shape)
    v1 = b.channel(1, p, 0.2)
    u = b.channel(1, p, 0.2, unity=True)
    core = b.den >= 1
    assert torch.allclose(v1[core], u[core])
    out = b.den == 0
    assert torch.allclose(u[out], p[out])
    rim = (b.den > 0) & (b.den < 1)
    assert torch.all(torch.abs(u[rim] - p[rim]) <= torch.abs(v1[rim] - p[rim]) + 1e-6)


def test_greedy_stopped_at_price_is_prefix_of_full_order():
    g = torch.Generator().manual_seed(1)
    f = torch.rand(14, 13, 12, generator=g, dtype=torch.float64) ** 4
    prof = [tukey(5, 0.5), tukey(4, 0.5), tukey(4, 0.25)]
    starts, gains = greedy(f, prof, 30)
    lam = gains[7]
    s2, g2 = greedy(f, prof, 30, lam)
    k = sum(1 for v in gains if v >= lam)
    assert s2 == starts[:k] and g2 == gains[:k]


def test_exact_resample_matches_skimage_order3():
    from skimage.transform import resize

    from triage.heavy.gpu_pre import resample_data

    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 6, 23, 19)).astype(np.float32)
    shape = [6, 31, 14]
    sep = np.zeros((1, *shape), np.float32)
    for s in range(6):
        sep[0, s] = resize(x[0, s], shape[1:], order=3, mode="edge", anti_aliasing=False)
    out = resample_data(torch.from_numpy(x), shape, [5.0, 0.8, 0.8], [5.0, 0.6, 1.1])
    assert np.array_equal(out.numpy(), sep)
    shape = [4, 17, 25]
    z = np.arange(4) * 6 / 4
    idx = np.clip(np.floor(z + 6 / 8 - 0.5 + 0.5).astype(int), 0, 5)
    inplane = np.stack([resize(x[0, s], shape[1:], order=3, mode="edge", anti_aliasing=False) for s in range(6)])
    out = resample_data(torch.from_numpy(x), shape, [5.0, 0.8, 0.8], [7.5, 0.73, 0.61])
    assert np.array_equal(out.numpy()[0], inplane[idx])
    shape = [9, 15, 22]
    ref = resize(x[0], shape, order=3, mode="edge", anti_aliasing=False)
    out = resample_data(torch.from_numpy(x), shape, [1.0, 1.0, 1.2], [0.7, 1.5, 1.0])
    assert np.abs(out.numpy()[0] - ref).max() <= 1e-6 * np.abs(ref).max()


def test_presence_triggers_only_for_classes_without_a_core():
    from triage.loop import presence

    shape = (20, 20, 20)
    trust = torch.zeros(shape)
    trust[:10] = 1.0
    trust[10:12] = 0.2
    lab_h = torch.zeros(shape, dtype=torch.long)
    lab_l = torch.zeros(shape, dtype=torch.long)
    lab_h[2:5, 2:5, 2:5] = 1
    lab_h[11, 3:6, 3:6] = 2
    lab_l[15:18, 15:18, 15:18] = 3
    lab_l[15, 2, 2] = 3
    out = presence(lab_h, lab_l, trust, 5, False)
    assert len(out) == 2
    assert all(p and abs(v - 0.25) < 1e-12 for v, _, _, p in out)
    cen = sorted(c for _, c, _, _ in out)
    assert np.allclose(cen[0], [11.0, 4.0, 4.0]) and np.allclose(cen[1], [16.0, 16.0, 16.0])
    only = presence(lab_h, lab_h, trust, 5, False)
    assert len(only) == 1 and np.allclose(only[0][1], [11.0, 4.0, 4.0])
