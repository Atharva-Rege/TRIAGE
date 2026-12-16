"""Check a TRIAGE weights folder (Hugging Face layout) against configs/release_points.yaml, without loading any checkpoint.

For every released (dataset, heavy model) pair of configs/release_points.yaml:
  - files present: scout/<ds>/best.pt, scout/<ds>/temperature.json, scout/<ds>/norm.json (CT datasets), the pair's lock file,
    heavy/<ds>/<heavy>/plans.json, dataset.json, fold_0/checkpoint_final.pth (.pt/.pth files are only stat-ed);
  - SHA-256 of every file listed in SHA256SUMS (if the folder has one) that the release uses; checkpoints only with --full-hash
    (they are read as bytes, never unpickled);
  - JSON files parse: temperature (T > 0), norm (CT statistics), plans (3d_fullres patch and spacing, identity transpose),
    dataset (labels, channels, file ending, number of classes);
  - the lock's operating point parses, agrees with release_points.yaml, and lies inside the search grids
    (tau, kappa, beta in configs/triage.yaml fit grids; lambda = lam_grid[lam_i]; heavy-grid prices = configs/triage_v13.yaml);
  - release_points.yaml covers all six datasets x two heavy models, with class-size floors for every scout channel.
  python tools/check_release.py <weights_dir> [--full-hash] [--allow-missing-norm]
Exit code 0 when nothing failed.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scout import config as C  # noqa: E402
from triage.infer import CT_DATASETS, DATASETS, HEAVIES, RELEASE_POINTS, load_release_points, read_lock  # noqa: E402

MAX_FREE_PRICES = 13  # 1e30, medians at the 11 greedy positions of triage/fit.py POSITIONS (<= k_max 48), -1


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Report:
    def __init__(self, quiet=False):
        self.fail, self.warn, self.ok, self.quiet = [], [], 0, quiet

    def check(self, cond, what, detail=""):
        if cond:
            self.ok += 1
            if not self.quiet:
                print(f"  ok    {what}")
        else:
            self.fail.append(f"{what}: {detail}" if detail else what)
            print(f"  FAIL  {what}" + (f": {detail}" if detail else ""))
        return cond

    def warning(self, what):
        self.warn.append(what)
        print(f"  WARN  {what}")


def read_sums(w):
    p = w / "SHA256SUMS"
    if not p.exists():
        return None
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            h, f = line.split(None, 1)
            out[f.strip().lstrip("*")] = h
    return out


def lambdas13():
    v = C.read_yaml("triage_v13.yaml")
    return [float(v["lambda_start"]) * float(v["lambda_factor"]) ** j for j in range(int(v["lambda_points"]))] + [-1.0]


def check_file(r, w, rel, sums, full_hash, required=True, seen=None):
    p = w / rel
    if seen is not None:
        if rel in seen:
            return p.exists()
        seen.add(rel)
    if not p.exists():
        if required:
            r.check(False, f"{rel} present", "missing")
        return False
    r.check(p.stat().st_size > 0, f"{rel} present ({p.stat().st_size / 2**20:.1f} MiB)", "empty file")
    if sums is not None:
        if rel not in sums:
            r.warning(f"{rel} not listed in SHA256SUMS")
        elif rel.endswith((".pt", ".pth")) and not full_hash:
            pass
        else:
            h = sha256(p)
            r.check(h == sums[rel], f"{rel} sha256", f"{h} != SHA256SUMS {sums[rel]}")
    return True


def check_json(r, p, what, test):
    try:
        d = json.loads(Path(p).read_text())
    except Exception as e:  # noqa: BLE001
        r.check(False, what, f"cannot parse ({e})")
        return None
    msg = test(d)
    r.check(msg is None, what, msg or "")
    return d


def temp_ok(d):
    t = d.get("T")
    return None if isinstance(t, (int, float)) and 0.05 <= float(t) <= 20.0 else f"T = {t!r} not in [0.05, 20]"


def norm_ok(d):
    keys = ("p005", "p995", "mean", "std")
    if any(not isinstance(d.get(k), (int, float)) for k in keys):
        return f"needs numeric {keys} (CT normalisation of scout.data.preprocess.compute_norm)"
    return None if d["p005"] < d["p995"] and d["std"] > 0 else "p005 < p995 and std > 0 required"


def plans_ok(d):
    try:
        c = d["configurations"]["3d_fullres"]
        patch, spacing = c["patch_size"], c["spacing"]
    except (KeyError, TypeError):
        return "no configurations/3d_fullres patch_size and spacing"
    if len(patch) != 3 or len(spacing) != 3:
        return f"3D patch and spacing expected, got {patch} / {spacing}"
    if list(d.get("transpose_forward", [0, 1, 2])) != [0, 1, 2]:
        return f"transpose_forward {d.get('transpose_forward')} (triage.geometry supports the identity only)"
    return None


def dataset_ok(ds, n_classes):
    def test(d):
        for k in ("labels", "channel_names", "file_ending"):
            if k not in d:
                return f"no '{k}'"
        n_ch = 4 if ds == "brats" else 1
        if len(d["channel_names"]) != n_ch:
            return f"{len(d['channel_names'])} channels, expected {n_ch}"
        if len(d["labels"]) != n_classes:
            return f"{len(d['labels'])} labels, release_points n_classes {n_classes}"
        regions = any(isinstance(v, (list, tuple)) for v in d["labels"].values())
        if regions != (ds == "brats"):
            return "region labels expected on BraTS only"
        return None

    return test


def check_point(r, ds, heavy, e, op, fitg):
    tag = f"{ds}/{heavy}"
    if e["family"] == "free":
        r.check(op["tau"] in fitg["tapers"], f"{tag} tau {op['tau']} in fit tapers {fitg['tapers']}")
    else:
        r.check(op["tau"] is None and e["family"] == "heavy_grid", f"{tag} heavy-grid family has no taper", f"family {e['family']}, tau {op['tau']}")
    r.check(op["kappa"] in fitg["kappas"], f"{tag} kappa {op['kappa']:g} in fit kappas")
    r.check(op["beta"] in fitg["betas"], f"{tag} beta {op['beta']:g} in fit betas {fitg['betas']}")
    grid = [float(v) for v in e["lam_grid"]]
    ok_i = 0 <= op["lam_i"] < len(grid)
    r.check(ok_i and grid[op["lam_i"]] == op["lam"], f"{tag} lambda {op['lam']:.6g} = lam_grid[{op['lam_i']}]",
            f"lam_grid[{op['lam_i']}] = {grid[op['lam_i']] if ok_i else 'out of range'}")
    r.check(op["lam"] > 0 and math.isfinite(op["lam"]) and op["lam"] < 1e29, f"{tag} lambda is a finite positive price", f"{op['lam']}")
    if e["family"] == "heavy_grid":
        r.check(grid == lambdas13(), f"{tag} lam_grid = configs/triage_v13.yaml prices")
    else:
        mono = all(a > b for a, b in zip(grid, grid[1:]))
        r.check(mono and grid[0] == 1e30 and grid[-1] == -1.0 and len(grid) <= MAX_FREE_PRICES, f"{tag} lam_grid has the shape of triage.fit.lambda_grid",
                f"{len(grid)} prices, first {grid[0]}, last {grid[-1]}, decreasing {mono}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--points", type=Path, default=RELEASE_POINTS)
    ap.add_argument("--full-hash", action="store_true", help="also hash the .pt/.pth checkpoints against SHA256SUMS (reads several GB)")
    ap.add_argument("--allow-missing-norm", action="store_true",
                    help="report a missing scout/<ds>/norm.json as a warning (e.g. a staging folder before the normalisation files are added)")
    ap.add_argument("-q", "--quiet", action="store_true", help="print failures and warnings only")
    a = ap.parse_args(argv)
    w = a.weights.resolve()
    if not w.is_dir():
        print(f"{w} is not a folder")
        return 2
    r = Report(a.quiet)
    points = load_release_points(a.points)
    tri = C.read_yaml("triage.yaml")
    fitg = {k: [float(v) for v in tri["fit"][k]] for k in ("tapers", "kappas", "betas")}
    sums = read_sums(w)
    print(f"weights {w}\nrelease points {a.points}\nSHA256SUMS: {'present, ' + str(len(sums)) + ' entries' if sums is not None else 'absent'}"
          f"{'' if a.full_hash or sums is None else ' (checkpoints: size only; --full-hash to hash them)'}")
    print("release_points.yaml")
    for ds in DATASETS:
        r.check(ds in points.get("pairs", {}) and all(h in points["pairs"][ds] for h in HEAVIES), f"{ds}: entries for {', '.join(HEAVIES)}")
        dd = points.get("datasets", {}).get(ds, {})
        n_ch = int(C.load(ds).scout.out_channels)
        fl = dd.get("floors") or []
        r.check(len(fl) == n_ch and all(float(v) >= 1.0 for v in fl), f"{ds}: {n_ch} class-size floors >= 1 (scout channels)", f"{len(fl)} floors")
    seen = set()
    for ds in DATASETS:
        for heavy in HEAVIES:
            e = points["pairs"].get(ds, {}).get(heavy)
            if e is None:
                continue
            print(f"{ds} / {heavy}  ({e['family']}, {e['lock']})")
            sd = f"scout/{ds}"
            check_file(r, w, f"{sd}/best.pt", sums, a.full_hash, seen=seen)
            if check_file(r, w, f"{sd}/temperature.json", sums, a.full_hash, seen=seen) and f"{sd}/temperature.json#parsed" not in seen:
                seen.add(f"{sd}/temperature.json#parsed")
                check_json(r, w / sd / "temperature.json", f"{sd}/temperature.json parses, temperature in range", temp_ok)
            if ds in CT_DATASETS and f"{sd}/norm.json#done" not in seen:
                seen.add(f"{sd}/norm.json#done")
                if (w / sd / "norm.json").exists():
                    check_file(r, w, f"{sd}/norm.json", sums, a.full_hash)
                    check_json(r, w / sd / "norm.json", f"{sd}/norm.json parses (CT normalisation)", norm_ok)
                elif a.allow_missing_norm:
                    r.warning(f"{sd}/norm.json missing (needed by triage.infer for the scout's CT normalisation; data/scout/{ds}/norm.json of the training run)")
                else:
                    r.check(False, f"{sd}/norm.json present", f"missing; triage.infer needs the scout's CT normalisation (data/scout/{ds}/norm.json of the training run)")
            if check_file(r, w, e["lock"], sums, a.full_hash, seen=seen):
                try:
                    op = read_lock(w / e["lock"], ds, heavy, e)
                    r.check(True, f"{e['lock']}: {ds}/{heavy} selected parses and equals release_points "
                                  f"(tau {op['tau']}, kappa {op['kappa']:g}, beta {op['beta']:g}, lambda {op['lam']:.4g}, index {op['lam_i']})")
                    check_point(r, ds, heavy, e, op, fitg)
                except (ValueError, KeyError, TypeError) as ex:
                    r.check(False, f"{e['lock']}: {ds}/{heavy} operating point", str(ex))
            hd = f"heavy/{ds}/{heavy}"
            if check_file(r, w, f"{hd}/plans.json", sums, a.full_hash, seen=seen):
                check_json(r, w / hd / "plans.json", f"{hd}/plans.json parses (3d_fullres, identity transpose)", plans_ok)
            if check_file(r, w, f"{hd}/dataset.json", sums, a.full_hash, seen=seen):
                check_json(r, w / hd / "dataset.json", f"{hd}/dataset.json parses ({points['datasets'][ds]['n_classes']} classes)",
                           dataset_ok(ds, int(points["datasets"][ds]["n_classes"])))
            check_file(r, w, f"{hd}/fold_0/checkpoint_final.pth", sums, a.full_hash, seen=seen)
    if sums is not None:
        gone = [f for f in sums if not (w / f).exists()]
        r.check(not gone, "every file of SHA256SUMS present", ", ".join(gone[:5]))
    print(f"\n{r.ok} checks passed, {len(r.warn)} warnings, {len(r.fail)} failed")
    for f in r.fail:
        print("  FAIL " + f)
    return 1 if r.fail else 0


if __name__ == "__main__":
    sys.exit(main())
