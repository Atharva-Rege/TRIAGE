"""triage.infer, configs/release_points.yaml and tools/check_release.py. The first part needs neither PyTorch nor data; the last tests
(marked) compare the inference helpers with the paper's runners on a tiny fake heavy model and need PyTorch (CPU)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from scout import config as C
from triage import infer as I

ROOT = Path(__file__).resolve().parents[1]
POINTS = I.load_release_points()
PAIRS = [(ds, h) for ds in I.DATASETS for h in I.HEAVIES]
FALLBACK = {("kits", "umamba_bot"), ("pancreas", "umamba_bot"), ("liver", "nnunet_3d_fullres")}  # paper: heavy-grid fallback pairs


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------------------------- CLI parsing

def test_cli_required_and_defaults():
    a = I.parse_args(["--weights", "w", "--dataset", "amos", "--heavy", "umamba_bot", "--input", "x.nii.gz", "--output", "o"])
    assert (a.weights, a.dataset, a.heavy, a.input, a.output) == ("w", "amos", "umamba_bot", "x.nii.gz", "o")
    assert a.device == "cuda:0" and not a.no_mirroring_override and not a.save_windows and not a.keep_work and a.stage is None
    a = I.parse_args(["--weights", "w", "--dataset", "brats", "--heavy", "nnunet_3d_fullres", "--input", "i", "--output", "o", "--device", "cuda:1",
                      "--no-mirroring-override", "--save-windows"])
    assert a.device == "cuda:1" and a.no_mirroring_override and a.save_windows


@pytest.mark.parametrize("argv", [
    ["--weights", "w", "--dataset", "amos", "--heavy", "nnunet_3d_fullres", "--input", "i"],                           # no --output
    ["--weights", "w", "--dataset", "flare", "--heavy", "nnunet_3d_fullres", "--input", "i", "--output", "o"],         # unknown dataset
    ["--weights", "w", "--dataset", "amos", "--heavy", "segresnet", "--input", "i", "--output", "o"],                  # not released
    ["--weights", "w", "--dataset", "amos", "--heavy", "umamba_bot", "--input", "i", "--output", "o", "--device", "cpu"],
    ["--stage", "heavy"],                                                                                                 # stage without spec
])
def test_cli_rejects(argv):
    with pytest.raises(SystemExit):
        I.parse_args(argv)


def test_cli_internal_stage():
    a = I.parse_args(["--stage", "scout", "--spec", "s.json"])
    assert a.stage == "scout" and a.spec == "s.json"


# ------------------------------------------------------------------------------------------------------------- release points

def test_release_points_cover_every_pair():
    assert set(POINTS["pairs"]) == set(I.DATASETS)
    for ds, h in PAIRS:
        e = I.release_entry(POINTS, ds, h)
        assert e["family"] == ("heavy_grid" if (ds, h) in FALLBACK else "free"), (ds, h)
        assert e["lock"] == (f"locks/grid_{ds}_{h}.json" if (ds, h) in FALLBACK else
                             "locks/v12.json" if ds in ("amos", "brats", "kits", "pancreas") else f"locks/v12_{ds}_{h}.json"), (ds, h)


def test_release_points_values_inside_grids():
    tri = C.read_yaml("triage.yaml")
    v13 = C.read_yaml("triage_v13.yaml")
    l13 = [float(v13["lambda_start"]) * float(v13["lambda_factor"]) ** j for j in range(int(v13["lambda_points"]))] + [-1.0]
    for ds, h in PAIRS:
        e = POINTS["pairs"][ds][h]
        assert (e["tau"] is None) == (e["family"] == "heavy_grid")
        if e["tau"] is not None:
            assert e["tau"] in tri["fit"]["tapers"]
        assert e["kappa"] in [float(k) for k in tri["fit"]["kappas"]] and e["beta"] in tri["fit"]["betas"]
        assert e["lam_grid"][e["lam_i"]] == e["lam"] and 0 < e["lam"] < 1e29
        if e["family"] == "heavy_grid":
            assert e["lam_grid"] == l13
        t = e["paper_test"]
        assert t["passes_min"] <= t["passes_mean"] <= t["passes_max"] and t["example"]["passes"] >= t["example"]["windows"]


def test_release_points_floors_match_scout_channels():
    for ds in I.DATASETS:
        d = POINTS["datasets"][ds]
        assert len(d["floors"]) == int(C.load(ds).scout.out_channels)
        assert all(f >= 1.0 for f in d["floors"])
        assert (d["floors"][0] == 1.0) == (ds != "brats")  # background floor 1 except BraTS regions (triage.gain.class_floors)
        assert d["modality"] == ("mri" if ds == "brats" else "ct")


def test_constants_are_the_paper_runners():
    k = I.triage_constants()
    assert k["step"] == 0.5 and k["free"] == {"router": "risk", "pool": 2, "k_max": 48}
    assert k["heavy_grid"] == {"router": "risk", "k_max": 100000, "stride": 2}
    assert k["heavy_env"] == {"nnunet_3d_fullres": "nnunet", "umamba_bot": "umamba"}


# ---------------------------------------------------------------------------------------------------------------- lock parsing

def lock_record(entries):
    pairs = {}
    for (ds, h), e in entries.items():
        sel = {"kappa": e["kappa"], "beta": e["beta"], "lam": e["lam"], "lam_i": e["lam_i"], "passes": 1.0}
        if e["family"] == "free":
            sel["taper"] = e["tau"]
        else:
            sel["family"] = "heavy_grid"
        pairs.setdefault(ds, {})[h] = {"selected": sel, "select_sha256": "0" * 64, "fit_rows_sha256": "0" * 64}
    return {"created": "test", "plan_gates_sha256": "0" * 64, "pairs": pairs}


@pytest.mark.parametrize("ds,h", PAIRS)
def test_read_lock_roundtrip(tmp_path, ds, h):
    e = POINTS["pairs"][ds][h]
    p = tmp_path / "lock.json"
    p.write_text(json.dumps(lock_record({(ds, h): e})))
    op = I.read_lock(p, ds, h, e)
    assert op == {"family": e["family"], "tau": e["tau"], "kappa": e["kappa"], "beta": e["beta"], "lam": e["lam"], "lam_i": e["lam_i"]}


def test_read_lock_rejects(tmp_path):
    e = POINTS["pairs"]["amos"]["nnunet_3d_fullres"]
    p = tmp_path / "lock.json"
    p.write_text(json.dumps(lock_record({("amos", "nnunet_3d_fullres"): dict(e, kappa=3.0)})))
    with pytest.raises(ValueError, match="disagree"):
        I.read_lock(p, "amos", "nnunet_3d_fullres", e)
    with pytest.raises(ValueError, match="no entry"):
        I.read_lock(p, "amos", "umamba_bot")
    rec = lock_record({("kits", "umamba_bot"): POINTS["pairs"]["kits"]["umamba_bot"]})
    rec["pairs"]["kits"]["umamba_bot"]["selected"] = None  # as locks/v12_kits_umamba_bot.json
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="selected: null"):
        I.read_lock(p, "kits", "umamba_bot")


# ---------------------------------------------------------------------------------------------------------- synthetic weights

def fake_weights(root, norm=True):
    """A weights folder in the Hugging Face layout with tiny stand-ins for the checkpoints, and SHA256SUMS."""
    files = {}
    for ds in I.DATASETS:
        files[f"scout/{ds}/best.pt"] = b"not a checkpoint"
        files[f"scout/{ds}/temperature.json"] = json.dumps({"T": 1.5, "nll_before": 0.1, "nll_after": 0.09}).encode()
        if norm and ds in I.CT_DATASETS:
            files[f"scout/{ds}/norm.json"] = json.dumps({"kind": "ct_foreground", "p005": -980.0, "p995": 1200.0, "mean": 80.0, "std": 150.0, "n": 1}).encode()
        n = POINTS["datasets"][ds]["n_classes"]
        if ds == "brats":
            labels = {"background": 0, "whole tumor": [1, 2, 3], "tumor core": [1, 3], "enhancing tumor": [3]}
            ch = {"0": "T1C", "1": "T1", "2": "T2F", "3": "T2W"}
        else:
            labels, ch = {"background": 0, **{f"c{i}": i for i in range(1, n)}}, {"0": "CT"}
        for h in I.HEAVIES:
            d = f"heavy/{ds}/{h}"
            files[f"{d}/plans.json"] = json.dumps({"transpose_forward": [0, 1, 2], "configurations": {"3d_fullres": {"patch_size": [64, 64, 64],
                                                                                                                       "spacing": [1.0, 1.0, 1.0]}}}).encode()
            files[f"{d}/dataset.json"] = json.dumps({"labels": labels, "channel_names": ch, "file_ending": ".nii.gz"}).encode()
            files[f"{d}/fold_0/checkpoint_final.pth"] = b"not a checkpoint either"
    groups = {}
    for ds, h in PAIRS:
        groups.setdefault(POINTS["pairs"][ds][h]["lock"], {})[(ds, h)] = POINTS["pairs"][ds][h]
    for lock, entries in groups.items():
        files[lock] = json.dumps(lock_record(entries)).encode()
    for rel, b in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    (root / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(b).hexdigest()}  {rel}\n" for rel, b in sorted(files.items())))
    return root


def test_check_release_on_synthetic_weights(tmp_path):
    cr = load_tool("check_release")
    w = fake_weights(tmp_path / "w")
    assert cr.main([str(w), "-q", "--full-hash"]) == 0
    (w / "heavy" / "amos" / "umamba_bot" / "plans.json").write_text("{}")  # breaks parse and checksum
    assert cr.main([str(w), "-q"]) == 1


def test_check_release_norm_and_lock_mismatch(tmp_path):
    cr = load_tool("check_release")
    w = fake_weights(tmp_path / "w", norm=False)
    assert cr.main([str(w), "-q"]) == 1
    assert cr.main([str(w), "-q", "--allow-missing-norm"]) == 0
    lock = w / "locks" / "grid_liver_nnunet_3d_fullres.json"
    rec = json.loads(lock.read_text())
    rec["pairs"]["liver"]["nnunet_3d_fullres"]["selected"]["lam"] = 0.0007
    lock.write_text(json.dumps(rec))
    assert cr.main([str(w), "-q", "--allow-missing-norm"]) == 1


# --------------------------------------------------------------------------------------------------------------------- inputs

def touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")
    return p


def test_find_cases_ct(tmp_path):
    d = tmp_path / "in"
    for n in ("amos_0001.nii.gz", "amos_0002_0000.nii.gz", "s0013.nii", "notes.txt"):
        touch(d / n)
    cases = I.find_cases(d, "amos")
    assert [c for c, _ in cases] == ["amos_0001", "amos_0002", "s0013"] and all(len(f) == 1 for _, f in cases)
    assert I.find_cases(d / "amos_0001.nii.gz", "kits") == [("amos_0001", [str(d / "amos_0001.nii.gz")])]
    touch(d / "amos_0002_0001.nii.gz")
    with pytest.raises(ValueError, match="one CT channel"):
        I.find_cases(d, "amos")
    with pytest.raises(FileNotFoundError):
        I.find_cases(tmp_path / "nothing", "amos")


def test_find_cases_brats(tmp_path):
    a = tmp_path / "in" / "BraTS-GLI-00003-000"
    for m in ("t2w", "t1c", "seg", "t2f", "t1n"):
        touch(a / f"BraTS-GLI-00003-000-{m}.nii.gz")
    b = tmp_path / "in" / "case_b"
    for i in (3, 0, 2, 1):
        touch(b / f"case_b_{i:04d}.nii.gz")
    one = I.find_cases(a, "brats")
    assert one[0][0] == "BraTS-GLI-00003-000" and [Path(f).name.split("-")[-1] for f in one[0][1]] == [f"{m}.nii.gz" for m in I.BRATS_MODALITIES]
    both = dict(I.find_cases(tmp_path / "in", "brats"))
    assert [Path(f).name for f in both["case_b"]] == [f"case_b_{i:04d}.nii.gz" for i in range(4)]
    touch(tmp_path / "in" / "broken" / "x-t1c.nii.gz")
    with pytest.raises(ValueError, match="four sequences"):
        I.find_cases(tmp_path / "in", "brats")


def test_plan_builds_runner_specs(tmp_path):
    w = fake_weights(tmp_path / "w")
    touch(tmp_path / "in" / "case_00001.nii.gz")
    for ds, h in (("kits", "nnunet_3d_fullres"), ("kits", "umamba_bot")):
        a = I.parse_args(["--weights", str(w), "--dataset", ds, "--heavy", h, "--input", str(tmp_path / "in"), "--output", str(tmp_path / "out")])
        sc, hv, cases, _ = I.plan(a)
        e = POINTS["pairs"][ds][h]
        assert cases == [("case_00001", [str(tmp_path / "in" / "case_00001.nii.gz")])]
        assert hv["family"] == e["family"] and hv["point"]["lam"] == e["lam"] and hv["point"]["kappa"] == e["kappa"]
        assert hv["floors"] == POINTS["datasets"][ds]["floors"] and hv["model_dir"].endswith(str(Path("heavy") / ds / h))
        assert sc["norm"].endswith(str(Path("scout") / ds / "norm.json")) and sc["record"]["deviations"] == []
        if e["family"] == "free":
            assert (hv["pool"], hv["k_max"], hv["router"]) == (2, 48, "risk")
        else:
            assert (hv["stride"], hv["k_max"], hv["router"]) == (2, 100000, "risk")
    a = I.parse_args(["--weights", str(w), "--dataset", "amos", "--heavy", "nnunet_3d_fullres", "--input", str(tmp_path / "in"), "--output",
                      str(tmp_path / "out"), "--no-mirroring-override"])
    _, hv, _, _ = I.plan(a)
    assert hv["point"]["kappa"] == 0.0 and POINTS["pairs"]["amos"]["nnunet_3d_fullres"]["kappa"] == 10.0
    (w / "scout" / "amos" / "norm.json").unlink()
    with pytest.raises(FileNotFoundError, match="norm.json"):
        I.plan(a)


# ------------------------------------------------------------------------- inference helpers = the paper's runners (needs PyTorch)

class FakeHeavy:
    """Stand-in for triage.heavy.nnunet.NnunetHeavy: a fixed random linear 'network' per voxel, nnU-Net's mirroring arithmetic."""

    def __init__(self, torch, n_out=3, patch=(8, 10, 6)):
        self.t = torch
        self.n_out, self.patch, self.regions = n_out, patch, False
        self.flips = [(2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]
        self.device = torch.device("cpu")
        g = torch.Generator().manual_seed(1)
        self.W = torch.randn(n_out, 2, generator=g)

    def net(self, w):  # w: (1, 2, *patch)
        return self.t.einsum("oc,bczyx->bozyx", self.W, w) + self.t.linspace(0, 0.3, self.n_out).view(1, -1, 1, 1, 1) * w[:, :1].roll(1, 2)

    def crop(self, x, st):
        return x[(slice(None),) + tuple(slice(s, s + q) for s, q in zip(st, self.patch))][None]

    def window(self, x, st):
        return self.net(self.crop(x, st))[0]

    def mirrored(self, x, st, base):
        w = self.crop(x, st)
        out = base[None].clone()
        for f in self.flips:
            out += self.t.flip(self.net(self.t.flip(w, f)), f)
        return out[0] / (len(self.flips) + 1)

    def prob(self, lg):
        return self.t.softmax(lg.float(), 0)


def windows_setup(torch):
    torch.manual_seed(0)
    h = FakeHeavy(torch)
    x = torch.randn(2, 20, 24, 16)
    starts = [(0, 0, 0), (12, 14, 10), (5, 7, 3), (12, 0, 10), (0, 14, 0), (6, 6, 6)]
    gains = [0.9, 0.5, 0.31, 0.3, 0.1, 0.05]
    n_h, floor_h = torch.tensor([5000.0, 300.0, 40.0]), torch.tensor([1.0, 100.0, 60.0])
    return h, x, starts, gains, n_h, floor_h


def test_free_point_equals_fit_case_and_save_point():
    torch = pytest.importorskip("torch")
    from triage.fuse import window_profile
    from triage.heavy.worker import free_point, fuse_free, mirror_set, risk_mass

    h, x, starts, gains, n_h, floor_h = windows_setup(torch)
    taper, lam, dev = 0.25, 0.3, torch.device("cpu")
    # fit_case: identity and mirrored probabilities of every window (float16), risk mass of the identity pass
    q_id, q_mir, R = [], [], []
    for st in starts:
        lg = h.window(x, st)
        q = h.prob(lg)
        R.append(risk_mass(h, q, window_profile(h.patch, st, x.shape[1:], taper, h.device), n_h, floor_h))
        q_id.append(q.to(dev, torch.float16))
        q_mir.append(h.prob(h.mirrored(x, st, lg)).to(dev, torch.float16))
    K = sum(1 for g in gains if g >= lam)
    kappa = 7 * lam / sorted(R[:K])[K // 2]  # mirrors part of the K windows
    M = set(mirror_set(K, R, kappa, lam, len(h.flips)))
    assert 0 < len(M) < K
    ref = fuse_free(h, K, M, starts, q_id, q_mir, x.shape[1:], dev, taper)  # save_point's fusion
    for k in (kappa, 0.0, 1e9):
        blend, K2, passes, R2, flags = free_point(h, x, starts, gains, lam, k, taper, n_h, floor_h, dev)
        Mk = set(mirror_set(K, R, k, lam, len(h.flips)))
        exp = fuse_free(h, K, Mk, starts, q_id, q_mir, x.shape[1:], dev, taper) if k != kappa else ref
        assert K2 == K and R2 == R[:K] and {i for i, f in enumerate(flags) if f} == Mk and passes == K + len(h.flips) * len(Mk)
        assert torch.equal(blend.num, exp.num) and torch.equal(blend.den, exp.den)


def test_run_windows13_equals_test13_loop():
    torch = pytest.importorskip("torch")
    from triage.heavy.v13 import LogitBlend, run_windows13
    from triage.heavy.worker import risk_mass

    h, x, starts, _, n_h, floor_h = windows_setup(torch)
    z = [torch.linspace(-1, 1, p) for p in h.patch]
    g = torch.exp(-0.5 * (z[0][:, None, None] ** 2 + z[1][None, :, None] ** 2 + z[2][None, None, :] ** 2) / 0.25 ** 2)
    g, dev, extra, lam = g / g.max(), torch.device("cpu"), len(h.flips), 0.002
    R = [risk_mass(h, h.prob(h.window(x, st)), g, n_h, floor_h) for st in starts]
    for kappa in (0.0, 7 * lam / sorted(R)[len(R) // 2], 1e9):
        # the loop of test13_case before it was factored out (git history), verbatim
        ref, passes, mirrored = LogitBlend(h.n_out, x.shape[1:], dev), 0, 0
        for st in starts:
            lg = h.window(x, st)
            passes += 1
            if kappa >= 1e9 or (kappa > 0 and kappa * risk_mass(h, h.prob(lg), g, n_h, floor_h) >= extra * lam):
                lg = h.mirrored(x, st, lg)
                passes += extra
                mirrored += 1
            ref.add(st, lg, g)
        blend, p2, m2, flags = run_windows13(h, x, starts, g, kappa, lam, n_h, floor_h, dev)
        assert (p2, m2, sum(flags)) == (passes, mirrored, mirrored)
        assert torch.equal(blend.num, ref.num) and torch.equal(blend.den, ref.den)
