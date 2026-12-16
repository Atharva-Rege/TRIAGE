import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from scout import config as C
from scout.io import now, read_json, write_json


def cuda_sync():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


class Timer:
    def __init__(self, sync=True):
        self.sync = sync
        self.t = {}

    @contextmanager
    def __call__(self, name):
        if self.sync:
            cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                cuda_sync()
            self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0

    def total(self):
        return float(sum(self.t.values()))


def reset_peak():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_mem_gb():
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    return 0.0


def nvidia_smi_mem(gpu=None):
    try:
        cmd = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        vals = {int(a.split(",")[0]): float(a.split(",")[1]) for a in out}
        if gpu is None:
            return vals
        return vals.get(int(gpu), 0.0)
    except Exception:
        return None


def done_path(d):
    return Path(d) / "DONE.json"


def is_done(d, cfg_hash=None):
    p = done_path(d)
    if not p.exists():
        return False
    if cfg_hash is None:
        return True
    try:
        return read_json(p).get("config_hash") == cfg_hash
    except Exception:
        return False


def write_done(d, cfg_obj, timings=None, extra=None):
    rec = {
        "config_hash": C.config_hash(cfg_obj),
        "git_hash": C.git_hash(),
        "code_hash": C.code_hash(),
        "finished": now(),
        "timings": timings or {},
        "host": os.uname().nodename,
    }
    if extra:
        rec.update(extra)
    write_json(done_path(d), rec)
    return rec


def stage_guard(d, cfg_obj, force, log=print):
    h = C.config_hash(cfg_obj)
    if not force and is_done(d, h):
        log(f"skip {d}: DONE.json present with matching config hash")
        return True
    if not force and is_done(d):
        log(f"note {d}: DONE.json present with different config hash, rerunning")
    return False


def dumps(o):
    return json.dumps(o, default=str)
