import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
S26 = np.ones((3, 3, 3), bool)
VMIN = 50.0
SETS = {"kits": {"tumour": (2,), "mass": (2, 3)}, "pancreas": {"tumour": (2,)}, "liver": {"tumour": (2,)}}
PAIRS = {"kits": {"nnunet_3d_fullres": {"S": "scout_only", "H": "nnunet_3d_fullres", "H0": "nnunet_3d_fullres_tta0_s0.5",
                                        "T": "triage_nnunet_3d_fullres_risk_lamstar", "T12": "triage_nnunet_3d_fullres_v12"},
                  "umamba_bot": {"S": "scout_only", "H": "umamba_bot_tta1_s0.5", "H0": "umamba_bot", "T": "triage_umamba_bot_risk_lamstar"}},
         "pancreas": {"nnunet_3d_fullres": {"S": "scout_only", "H": "nnunet_3d_fullres", "H0": "nnunet_3d_fullres_tta0_s0.5",
                                            "T": "triage_nnunet_3d_fullres_risk_lamstar"}},
         # 2026-10-27, post hoc: the prospective cohort (PLAN 4c.13; v1.3 primary, v1.2 = v1 for U-Mamba, v1.2 declines for nnU-Net)
         "liver": {"umamba_bot": {"S": "scout_only", "H": "umamba_bot_tta1_s0.5", "H0": "umamba_bot", "T": "triage_umamba_bot_v12",
                                  "T13": "triage_umamba_bot_v13"},
                   "nnunet_3d_fullres": {"S": "scout_only", "H": "nnunet_3d_fullres", "H0": "nnunet_3d_fullres_tta0_s0.5",
                                         "T13": "triage_nnunet_3d_fullres_v13"}}}


def load(p):
    img = nib.load(str(p))
    return np.asarray(img.dataobj).astype(np.uint8), float(np.prod(img.header.get_zooms()[:3]))


def case_job(args):
    ds, cid, gt_path, tags = args
    gt, vox = load(gt_path)
    preds = {t: load(ROOT / "results" / ds / t / "predictions" / f"{cid}.nii.gz")[0] for t in tags}
    out = {"case": cid, "sets": {}}
    for name, labs in SETS[ds].items():
        G = np.isin(gt, labs)
        D = ndimage.binary_dilation(G, S26)
        groups, ng = ndimage.label(D, S26)
        gsize = np.bincount(groups[G], minlength=ng + 1) * vox
        keep = [g for g in range(1, ng + 1) if gsize[g] > VMIN]
        les = {"n_all": int(ng), "n_kept": len(keep), "vol_mm3": [float(gsize[g]) for g in keep], "det": {}, "cov10": {}, "fp": {}}
        for t, P in preds.items():
            PL = np.isin(P, labs)
            hit = np.bincount(groups[PL & D], minlength=ng + 1)
            inside = np.bincount(groups[PL & G], minlength=ng + 1)
            gvox = np.bincount(groups[G], minlength=ng + 1)
            les["det"][t] = [bool(hit[g] > 0) for g in keep]
            les["cov10"][t] = [bool(inside[g] >= 0.1 * gvox[g]) for g in keep]
            cc, nc = ndimage.label(PL, S26)
            touch = np.unique(cc[PL & D])
            les["fp"][t] = int(nc - len(touch[touch > 0]))
        out["sets"][name] = les
    return out


def cp(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def summarize(rows, roles, rule="det", n_boot=5000):
    res = {}
    for name in rows[0]["sets"]:
        per = [(r["case"], r["sets"][name]) for r in rows]
        n_les = sum(s["n_kept"] for _, s in per)
        m = {"lesions": n_les, "dropped_le_50mm3": sum(s["n_all"] - s["n_kept"] for _, s in per), "methods": {}}
        bits = {role: np.concatenate([np.array(s[rule][t], bool) for _, s in per]) if n_les else np.zeros(0, bool) for role, t in roles.items()}
        case_of = np.concatenate([np.full(s["n_kept"], i) for i, (_, s) in enumerate(per)]) if n_les else np.zeros(0, int)
        for role, t in roles.items():
            tp = int(bits[role].sum())
            fp = int(sum(s["fp"][t] for _, s in per))
            m["methods"][role] = {"tag": t, "sensitivity": tp / max(n_les, 1), "sens_ci": cp(tp, n_les), "fp_per_scan": fp / len(per),
                                  "f1": 2 * tp / max(2 * tp + (n_les - tp) + fp, 1)}
        S, H = bits["S"], bits["H"]
        miss = ~S
        for tr in [r for r in roles if r.startswith("T")]:
            T = bits[tr]
            den = int((miss & H).sum())
            num = int((miss & H & T).sum())
            lost, gained = int((H & ~T).sum()), int((~H & T).sum())
            rng = np.random.default_rng(0)
            ncase = len(per)
            diffs = []
            for _ in range(n_boot):
                pick = rng.integers(0, ncase, ncase)
                sel = np.concatenate([np.flatnonzero(case_of == c) for c in pick]) if n_les else np.zeros(0, int)
                diffs.append(((H[sel] & ~T[sel]).sum() - (~H[sel] & T[sel]).sum()) / max(len(sel), 1))
            m[tr] = {"scout_missed": int(miss.sum()), "scout_missed_heavy_found": den, "rescued": num, "rescue_rate": (num / den) if den else None,
                     "rescue_ci": cp(num, den), "lost": lost, "gained": gained,
                     "mcnemar_p": float(binomtest(lost, lost + gained, 0.5).pvalue) if lost + gained else 1.0,
                     "lost_minus_gained_per_lesion": (lost - gained) / max(n_les, 1), "upper95": float(np.percentile(diffs, 95)),
                     "noninferior_2_per_100": bool(np.percentile(diffs, 95) <= 0.02)}
        res[name] = m
    return res


def main():
    from scout.data.index import load_index
    from scout.data.splits import load_splits
    from triage import config as T

    ds, heavy = sys.argv[1], sys.argv[2]
    d = T.paths(ds)["root"] / "lesion"
    d.mkdir(parents=True, exist_ok=True)
    out = str(d / f"{heavy}.jsonl")
    cfg = T.load(ds)
    idx = load_index(ds, cfg)
    ids = load_splits(ds, cfg)["test"]
    roles = PAIRS[ds][heavy]
    tags = sorted(set(roles.values()))
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(case_job, [(ds, c, idx["cases"][c]["label"], tags) for c in ids]))
    Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = {"ds": ds, "heavy": heavy, "cases": len(rows), "primary": summarize(rows, roles, "det"), "secondary_cov10": summarize(rows, roles, "cov10")}
    Path(out.replace(".jsonl", "_summary.json")).write_text(json.dumps(res, indent=1))
    for name, m in res["primary"].items():
        print(f"{ds}/{heavy} {name}: {m['lesions']} lesions ({m['dropped_le_50mm3']} dropped <=50 mm3)")
        for role, v in m["methods"].items():
            print(f"   {role:4s} sens {v['sensitivity']:.3f} [{v['sens_ci'][0]:.3f}, {v['sens_ci'][1]:.3f}] FP/scan {v['fp_per_scan']:.2f} F1 {v['f1']:.3f}")
        for tr in [r for r in roles if r.startswith("T")]:
            v = m[tr]
            print(f"   {tr}: scout missed {v['scout_missed']}, of which heavy found {v['scout_missed_heavy_found']}, rescued {v['rescued']} "
                  f"(RR {v['rescue_rate']}), lost {v['lost']} gained {v['gained']} McNemar p {v['mcnemar_p']:.3f}, upper95 {v['upper95']:+.3f} NI {v['noninferior_2_per_100']}")


if __name__ == "__main__":
    main()
