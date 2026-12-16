import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_PY = ROOT / "envs" / "kitsmetrics" / "bin" / "python"


def _one(item):
    cid, pred, gt = item
    from kits23.configuration.labels import HEC_NAME_LIST
    from kits23.evaluation.metrics import compute_metrics_for_case

    m = compute_metrics_for_case(str(pred), str(gt))
    return [{"case": cid, "class": name, "dice": float(m[i, 0]), "sd": float(m[i, 1])} for i, name in enumerate(HEC_NAME_LIST)]


def worker(job_path, out_path, workers):
    with open(job_path) as f:
        items = json.load(f)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(_one, items) for r in rs]
    with open(out_path, "w") as f:
        json.dump(rows, f)


def kits_table(items, workers=16):
    import pandas as pd

    from scout.io import write_json

    tmp = Path(os.environ.get("TMPDIR", str(ROOT / "envs" / ".tmp"))) / f"kits_official_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    job = tmp / "items.json"
    out = tmp / "rows.json"
    write_json(job, [[c, str(p), str(g)] for c, p, g in items])
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([str(ENV_PY), str(Path(__file__).resolve()), str(job), str(out), str(workers)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"official KiTS metrics failed: {r.stderr[-2000:]}")
    with open(out) as f:
        return pd.DataFrame(json.load(f))


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
