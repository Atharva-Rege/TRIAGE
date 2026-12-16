import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "third_party" / "BraTS-2023-Metrics"
ENV_PY = ROOT / "envs" / "bratsmetrics" / "bin" / "python"


def _one(item):
    cid, pred, gt = item
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import metrics

    df = metrics.get_LesionWiseResults(str(pred), str(gt), "BraTS-GLI")
    rows = []
    for _, r in df.iterrows():
        rows.append({"case": cid, "class": r["Labels"], "lesion_dice": float(r["LesionWise_Score_Dice"]), "lesion_hd95": float(r["LesionWise_Score_HD95"]),
                     "legacy_dice": float(r["Legacy_Dice"]), "legacy_hd95": float(r["Legacy_HD95"])})
    return rows


def worker(job_path, out_path, workers):
    with open(job_path) as f:
        items = json.load(f)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(_one, items) for r in rs]
    with open(out_path, "w") as f:
        json.dump(rows, f)


def lesionwise_table(items, workers=16):
    import pandas as pd

    from scout.io import write_json

    tmp = Path(os.environ.get("TMPDIR", str(ROOT / "envs" / ".tmp"))) / f"lesionwise_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    job = tmp / "items.json"
    out = tmp / "rows.json"
    write_json(job, [[c, str(p), str(g)] for c, p, g in items])
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([str(ENV_PY), str(Path(__file__).resolve()), str(job), str(out), str(workers)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"lesion-wise metrics failed: {r.stderr[-2000:]}")
    with open(out) as f:
        return pd.DataFrame(json.load(f))


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
