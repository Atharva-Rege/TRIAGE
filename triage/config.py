from scout import config as C


def load(ds, smoke=None):
    cfg = C.load(ds, smoke)
    tri = C.read_yaml("triage.yaml")
    for k, h in C.read_yaml("triage_heavies.yaml").get("heavies", {}).items():
        if ds in h.get("datasets", []):
            tri["heavies"][k] = h
    cfg["triage"] = C.to_cfg(tri)
    cfg["triage_paths"] = paths(ds, smoke)
    return cfg


def paths(ds, smoke=None):
    w = C.work_root(smoke)
    r = w / "results" / "triage" / ds
    return {"root": r, "inventory": r / "inventory.json", "sim": r / "sim", "fit": r / "fit", "timing": w / "results" / ds / "timing"}


def nnunet_dataset(ds):
    return C.load_baselines().nnunet.dataset_names[ds]


def heavy_model_dir(ds, heavy, cfg=None):
    cfg = cfg or load(ds)
    h = cfg.triage.heavies[heavy]
    b = C.load_baselines()
    name = b[h.root].dataset_names[ds] if "dataset_names" in b[h.root] else nnunet_dataset(ds)
    return C.paths(ds)[h.root] / "results" / name / f"{h.trainer}__nnUNetPlans__{h.configuration}"


def heavy_val_dir(ds, heavy, cfg=None):
    return heavy_model_dir(ds, heavy, cfg) / f"fold_{int((cfg or load(ds)).triage.heavies[heavy].fold)}" / "validation"


def heavy_preprocessed(ds, heavy, cfg=None):
    h = (cfg or load(ds)).triage.heavies[heavy]
    return nnunet_preprocessed(ds, h.get("pre_root", "nnunet"))


def nnunet_preprocessed(ds, root="nnunet"):
    return C.paths(ds)[root] / "preprocessed" / nnunet_dataset(ds)
