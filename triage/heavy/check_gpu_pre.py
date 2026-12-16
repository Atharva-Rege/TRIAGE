import argparse
import json
import time
from pathlib import Path

import torch

from triage.heavy.gpu_pre import gpu_preprocess
from triage.heavy.monai_heavy import load_heavy

ROOT = Path(__file__).resolve().parents[2]


def cases_for(dataset, split, n):
    pre = ROOT / "data" / "nnunet" / "preprocessed" / dataset / "splits_final.json"
    ids = json.loads(pre.read_text())[0][split]
    return sorted(ids)[:n] if n else sorted(ids)


def images_for(dataset, cid):
    return sorted(str(p) for p in (ROOT / "data" / "nnunet" / "raw" / dataset / "imagesTr").glob(f"{cid}_[0-9][0-9][0-9][0-9].nii.gz"))


def compare(a, pa, b, pb):
    same = tuple(a.shape) == tuple(b.shape) and [list(map(int, v)) for v in pa["bbox_used_for_cropping"]] == [list(map(int, v)) for v in pb["bbox_used_for_cropping"]]
    same = same and tuple(map(int, pa["shape_after_cropping_and_before_resampling"])) == tuple(map(int, pb["shape_after_cropping_and_before_resampling"]))
    if not same:
        return {"same_geometry": False}
    d = (a - b).abs()
    return {"same_geometry": True, "max_abs": float(d.max()), "n_diff": int((d > 0).sum()), "n_vox": int(d.numel()),
            "fp16_diff": int((a.half() != b.half()).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    heavy = load_heavy(a.model_dir, 0, a.device)
    rows = []
    for cid in cases_for(a.dataset, a.split, a.n):
        img, props = heavy.read(images_for(a.dataset, cid))
        t0 = time.perf_counter()
        ref, pr = heavy.preprocess(img, dict(props))
        t1 = time.perf_counter()
        x, px = gpu_preprocess(heavy, img, dict(props))
        if x.is_cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        r = {"case": cid, "shape": list(ref.shape), "cpu_s": t1 - t0, "port_s": t2 - t1, **compare(ref.float(), pr, x.float().cpu(), px)}
        rows.append(r)
        print(json.dumps(r), flush=True)
    ok = all(r["same_geometry"] and r["fp16_diff"] == 0 for r in rows)
    summ = {"dataset": a.dataset, "model_dir": a.model_dir, "device": a.device, "cases": len(rows), "all_fp16_equal": ok,
            "all_exact": all(r["same_geometry"] and r["n_diff"] == 0 for r in rows), "max_abs": max((r.get("max_abs", float("inf")) for r in rows), default=None)}
    print(json.dumps(summ), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
