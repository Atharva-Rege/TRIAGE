import copy
import hashlib
import json
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATASETS = ("amos", "brats", "kits", "pancreas", "totalseg", "liver")
CT_DATASETS = ("amos", "kits", "pancreas", "totalseg", "liver")
BASELINE_TAGS = ("nnunet_3d_fullres", "nnunet_cascade", "nnunet_3d_lowres", "nnunet_2d", "umamba_bot", "segresnet", "segmamba", "segmambav2", "e2enet")
LIGHT_TAGS = ("scout_only", "fovea", "fovea_dense")


class Cfg(dict):
    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v

    def __setattr__(self, k, v):
        self[k] = v


def to_cfg(x):
    if isinstance(x, dict):
        return Cfg({k: to_cfg(v) for k, v in x.items()})
    if isinstance(x, list):
        return [to_cfg(v) for v in x]
    return x


def deep_update(base, upd):
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_yaml(name):
    with open(CONFIG_DIR / name) as f:
        return yaml.safe_load(f) or {}


def expand(p):
    """Expand ``~`` and environment variables such as ``${TRIAGE_DATA}`` (default ``<repo>/data/raw``) in configured data paths."""
    os.environ.setdefault("TRIAGE_DATA", str(ROOT / "data" / "raw"))
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


def is_smoke():
    return os.environ.get("SCOUT_SMOKE", "0") == "1"


def work_root(smoke=None):
    smoke = is_smoke() if smoke is None else smoke
    if smoke:
        return ROOT / read_yaml("smoke.yaml").get("work", "smoke")
    return ROOT


def load(ds, smoke=None):
    if ds not in DATASETS:
        raise ValueError(f"unknown dataset {ds}")
    smoke = is_smoke() if smoke is None else smoke
    cfg = read_yaml(f"{ds}.yaml")
    sm = read_yaml("smoke.yaml")
    if smoke:
        if "scout" in sm:
            cfg["scout"] = deep_update(cfg.get("scout", {}), sm["scout"])
        for key, v in sm.get("per_dataset", {}).get(ds, {}).items():
            cfg[key] = deep_update(cfg.get(key, {}), v)
    cfg["smoke"] = bool(smoke)
    cfg["smoke_cases"] = sm.get("cases", {}) if smoke else None
    cfg["data_root"] = str(expand(cfg["data_root"]))
    if "jsonl" in cfg:
        cfg["jsonl"] = str(expand(cfg["jsonl"]))
    if "zip" in cfg:
        cfg["zip"] = str(expand(cfg["zip"]))
    cfg["paths"] = paths(ds, smoke)
    return to_cfg(cfg)


def load_eval(smoke=None):
    smoke = is_smoke() if smoke is None else smoke
    e = read_yaml("eval.yaml")
    if smoke:
        e = deep_update(e, read_yaml("smoke.yaml").get("eval", {}))
    return to_cfg(e)


def is_ct(ds):
    return ds in CT_DATASETS


def load_baselines():
    return to_cfg(read_yaml("baselines.yaml"))


def dsv(ds, scout_variant="mamba"):
    return ds if scout_variant == "mamba" else f"{ds}_{scout_variant}"


def paths(ds, smoke=None):
    w = work_root(smoke)
    p = {
        "work": w,
        "logs": w / "logs",
        "index": w / "data" / "index" / f"{ds}.json",
        "splits": ROOT / "splits" / f"{ds}.json",
        "pre": w / "data" / "scout" / ds / "pre",
        "norm": w / "data" / "scout" / ds / "norm.json",
        "results": w / "results" / ds,
        "tables": w / "results" / "tables",
        "figures": w / "results" / "figures",
        "nnunet": w / "data" / "nnunet",
        "umamba": w / "data" / "umamba",
        "monai": w / "data" / "monai",
        "segmamba": w / "data" / "segmamba" / ds,
        "triage": w / "results" / "triage" / ds,
    }
    return {k: Path(v) for k, v in p.items()}


def variant_paths(ds, scout_variant="mamba", smoke=None):
    w = work_root(smoke)
    key = dsv(ds, scout_variant)
    return {
        "scout": w / "runs" / key / "scout",
        "temperature": w / "runs" / key / "temperature",
        "scout_pred": w / "data" / "scout" / key / "pred",
    }


def config_hash(obj):
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def expand_tags(ds, smoke=None):
    return list(load_eval(smoke).tags)


ROUTERS = ("oracle", "gain", "risk", "entropy", "fg", "random", "roi", "lc", "v2", "v2safe")
TRIAGE_RE = re.compile(r"^triage_(?P<heavy>[a-z0-9_]+)_(?P<router>" + "|".join(ROUTERS) + r")(?:_(?P<point>lamstar|full|k[0-9]+))?$")
KNOB_RE = re.compile(r"^(?P<heavy>nnunet_3d_fullres|umamba_bot|segresnet)_(?P<setting>tta[01]_s[0-9.]+)$")


def parse_tag(tag):
    if tag in BASELINE_TAGS:
        return to_cfg({"tag": tag, "kind": "baseline", "options": {}})
    if tag in LIGHT_TAGS:
        return to_cfg({"tag": tag, "kind": "light", "options": {}})
    m = TRIAGE_RE.match(tag)
    if m:
        return to_cfg({"tag": tag, "kind": "triage", "options": {k: v for k, v in m.groupdict().items() if v is not None}})
    m = KNOB_RE.match(tag)
    if m:
        return to_cfg({"tag": tag, "kind": "knob", "options": m.groupdict()})
    raise ValueError(f"cannot parse tag {tag}")


def git_hash():
    try:
        import subprocess

        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "nogit"


def code_hash():
    h = hashlib.sha1()
    for p in sorted(list((ROOT / "scout").rglob("*.py")) + list((ROOT / "triage").rglob("*.py"))):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]
