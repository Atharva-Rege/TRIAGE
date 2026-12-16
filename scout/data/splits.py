import random

from scout.io import read_json, write_json


def make_split_lists(ds, idx, cfg):
    seed = int(cfg.split.seed)
    rng = random.Random(seed)
    if ds == "brats":
        ids = sorted(idx["cases"])
        n_tr, n_va, n_te = int(cfg.split.train), int(cfg.split.val), int(cfg.split.test)
        if len(ids) != n_tr + n_va + n_te:
            raise ValueError(f"brats has {len(ids)} cases, split expects {n_tr + n_va + n_te}")
        rng.shuffle(ids)
        tr, va, te = ids[:n_tr], ids[n_tr:n_tr + n_va], ids[n_tr + n_va:]
    elif cfg.split.get("official", False):
        tr, va, te = ([c for c, v in idx["cases"].items() if v["source"] == k] for k in ("train", "val", "test"))
    elif "test_fraction" in cfg.split:
        ids = sorted(idx["cases"])
        rng.shuffle(ids)
        n_te = int(round(len(ids) * float(cfg.split.test_fraction)))
        te, pool = ids[:n_te], ids[n_te:]
        n_va = int(round(len(pool) * float(cfg.split.val_fraction)))
        va, tr = pool[:n_va], pool[n_va:]
    else:
        pool = sorted(c for c, v in idx["cases"].items() if v["source"] == "training")
        te = sorted(c for c, v in idx["cases"].items() if v["source"] == "validation")
        rng.shuffle(pool)
        n_va = int(round(len(pool) * float(cfg.split.val_fraction)))
        va, tr = pool[:n_va], pool[n_va:]
    return {"train": sorted(tr), "val": sorted(va), "test": sorted(te), "seed": seed}


def check_disjoint(s):
    a, b, c = set(s["train"]), set(s["val"]), set(s["test"])
    if a & b or a & c or b & c:
        raise AssertionError("splits overlap")


def make_splits(ds, idx, cfg, log=print):
    p = cfg.paths["splits"]
    if p.exists():
        s = read_json(p)
        check_disjoint(s)
        missing = [c for k in ("train", "val", "test") for c in s[k] if c not in idx["cases"]]
        if missing:
            raise RuntimeError(f"saved split {p} references {len(missing)} cases missing from index")
        log(f"splits exist at {p}, not regenerated")
        return s
    s = make_split_lists(ds, idx, cfg)
    check_disjoint(s)
    write_json(p, s)
    log(f"wrote splits {p}: train {len(s['train'])} val {len(s['val'])} test {len(s['test'])}")
    return s


def load_splits(ds, cfg):
    s = read_json(cfg.paths["splits"])
    check_disjoint(s)
    if cfg.smoke:
        n = cfg.smoke_cases
        s = {k: s[k][: int(n[k])] for k in ("train", "val", "test")}
    return s
