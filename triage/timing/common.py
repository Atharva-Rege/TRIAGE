import argparse
import json
import os
import subprocess
import threading
import time


ME = os.environ.get("USER") or __import__("pwd").getpwuid(os.getuid()).pw_name


def pid_user(pid):
    try:
        return subprocess.run(["ps", "-o", "user=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def gpu_start_state(gpu):
    """2026-11-24 timing_final: GPU state when a timing run starts: memory used, utilisation, other users' and our other processes."""
    try:
        u = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.strip().split(",")
        apps = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception:
        return {}
    procs = []
    for a in apps:
        if a.strip():
            pid, mem = [x.strip() for x in a.split(",")]
            if int(pid) != os.getpid():
                procs.append((pid, pid_user(pid), float(mem)))
    oth = [p for p in procs if p[1] != ME]
    return {"gpu_mem_used_start_mb": float(u[0]), "gpu_util_start": float(u[1]), "other_mem_start_mb": sum(p[2] for p in procs),
            "other_user_processes_start": len(oth), "other_user_mem_start_mb": sum(p[2] for p in oth),
            "other_users_start": sorted({p[1] or "?" for p in oth}), "our_other_mem_start_mb": sum(p[2] for p in procs if p[1] == ME)}


class GpuSampler(threading.Thread):
    def __init__(self, gpu_index, period=0.5):
        super().__init__(daemon=True)
        self.gpu = str(gpu_index)
        self.period = period
        self.util = []
        self.others = {}
        self.owner = {}  # 2026-11-24 timing_final: pid -> user, to tell other users' processes from our own helpers (scout server)
        self.stop_flag = threading.Event()
        self.me = os.getpid()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                u = subprocess.run(["nvidia-smi", "-i", self.gpu, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout.strip()
                self.util.append(float(u.split(",")[0]))
                apps = subprocess.run(["nvidia-smi", "-i", self.gpu, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
                for a in apps:
                    pid, mem = [x.strip() for x in a.split(",")]
                    if int(pid) != self.me:
                        self.others[pid] = max(self.others.get(pid, 0.0), float(mem))
                        if pid not in self.owner:
                            self.owner[pid] = pid_user(pid)
            except Exception:
                pass
            self.stop_flag.wait(self.period)

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=5)
        return {"gpu_util_mean": sum(self.util) / len(self.util) if self.util else None, "gpu_util_samples": len(self.util),
                "other_processes": len(self.others), "other_mem_mb": sum(self.others.values()),
                "other_user_processes": sum(1 for p in self.others if self.owner.get(p) != ME),
                "other_user_mem_mb": sum(m for p, m in self.others.items() if self.owner.get(p) != ME),
                "other_users": sorted({self.owner.get(p) or "?" for p in self.others if self.owner.get(p) != ME})}


class Energy:
    def __init__(self, gpu_index):
        import ctypes

        self.c = ctypes
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
            self.lib.nvmlInit_v2()
            self.h = ctypes.c_void_p()
            if self.lib.nvmlDeviceGetHandleByIndex_v2(int(gpu_index), ctypes.byref(self.h)) != 0:
                self.lib = None
        except OSError:
            self.lib = None

    def joules(self):
        if self.lib is None:
            return None
        e = self.c.c_ulonglong()
        return e.value / 1000.0 if self.lib.nvmlDeviceGetTotalEnergyConsumption(self.h, self.c.byref(e)) == 0 else None


def sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_loop(items, fn, repeats, out_path, method, extra, log=print):
    import torch

    start = gpu_start_state(os.environ.get("TIMING_GPU_INDEX", "0"))
    idle = GpuSampler(os.environ.get("TIMING_GPU_INDEX", "0"))
    idle.start()
    time.sleep(3.0)
    idle_stats = idle.stop()
    if os.environ.get("TIMING_WARMUP", "1") != "0":  # 2026-11-22: quick pass skips the warm-up volume on the slowest cells
        fn(items[0])
    sync()
    rows = []
    meter = Energy(os.environ.get("TIMING_GPU_INDEX", "0"))
    sampler = GpuSampler(os.environ.get("TIMING_GPU_INDEX", "0"))
    sampler.start()
    for rep in range(repeats):
        for it in items:
            torch.cuda.reset_peak_memory_stats()
            sync()
            e0 = meter.joules()
            t0 = time.perf_counter()
            res = fn(it)
            sync()
            dt = time.perf_counter() - t0
            e1 = meter.joules()
            stages = res.get("_stages") if isinstance(res, dict) else None
            rows.append({"method": method, "case": it["case"], "repeat": rep, "seconds": dt, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                         "energy_j": None if e0 is None or e1 is None else e1 - e0, **extra,
                         **({"stages": stages} if stages else {})})
        log(f"{method} repeat {rep}: median {sorted(r['seconds'] for r in rows if r['repeat'] == rep)[len(items) // 2]:.3f}s")
    stats = sampler.stop()
    # 2026-11-24 timing_final: shared = 1 when another user's process was on the GPU at start or during the run (or TIMING_SHARED=1)
    shared = int(os.environ.get("TIMING_SHARED") == "1" or start.get("other_user_processes_start", 0) > 0 or (stats.get("other_user_processes") or 0) > 0)
    with open(out_path, "a") as f:
        for r in rows:
            f.write(json.dumps({"shared": shared, **start, **r, "during": stats, "before": idle_stats}) + "\n")
    return rows


def runner_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))
