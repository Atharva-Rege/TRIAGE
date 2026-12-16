"""Python-environment helpers for the heavy-model subprocesses.

Each heavy model runs in its own conda environment under ``<repo>/envs/<name>`` (``scout``, ``nnunet``, ``umamba``, ``monai``);
see the README for how to create them. These helpers build the interpreter path and the process environment.
"""
import os

from scout import config as C

ROOT = C.ROOT


def env_python(env):
    return str(ROOT / "envs" / env / "bin" / "python")


def base_env(extra=None, gpu=None):
    e = dict(os.environ)
    for k in ("PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
        e.pop(k, None)
    e["PYTHONPATH"] = str(ROOT)
    e["TMPDIR"] = str(ROOT / "envs" / ".tmp")
    e["MPLCONFIGDIR"] = str(ROOT / "envs" / ".mpl_cache")
    e["XDG_CACHE_HOME"] = str(ROOT / "envs" / ".cache")
    e["TRITON_CACHE_DIR"] = str(ROOT / "envs" / ".triton_cache")
    if gpu is not None:
        e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if extra:
        e.update({k: str(v) for k, v in extra.items()})
    return e


def nnunet_env(kind, work, gpu, smoke):
    extra = {"nnUNet_raw": work / "raw", "nnUNet_preprocessed": work / "preprocessed", "nnUNet_results": work / "results",
             "nnUNet_n_proc_DA": 12, "nnUNet_def_n_proc": 8}
    if kind == "umamba":
        extra["SCOUT_PATCH_PATHS"] = 1
        if smoke:
            extra["SCOUT_NUM_EPOCHS"] = C.load_baselines().umamba.smoke_epochs
    return base_env(extra, gpu)
