import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from scout import config as C
from scout.io import read_json, write_json

BRATS_RE = re.compile(r"^BraTS-GLI-\d{5}-\d{3}$")


def build_brats_index(cfg, log=print):
    root = Path(cfg.data_root)
    cases = {}
    problems = {"missing_files": {}, "not_in_jsonl": [], "not_on_disk": [], "path_mismatch": []}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not BRATS_RE.match(d.name):
            continue
        files = {m: d / f"{d.name}-{m}.nii.gz" for m in list(cfg.channels) + ["seg"]}
        missing = [m for m, f in files.items() if not f.exists()]
        if missing:
            problems["missing_files"][d.name] = missing
            continue
        cases[d.name] = {"images": [str(files[m]) for m in cfg.channels], "label": str(files["seg"])}
    jl = {}
    with open(cfg.jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            jl[r["patient_id"]] = r
    for cid in cases:
        if cid not in jl:
            problems["not_in_jsonl"].append(cid)
        else:
            r = jl[cid]
            for m in cfg.channels:
                rel = r["modalities"].get(m, "")
                if not rel.endswith(f"{cid}/{cid}-{m}.nii.gz"):
                    problems["path_mismatch"].append([cid, m, rel])
            if not r.get("mask", "").endswith(f"{cid}/{cid}-seg.nii.gz"):
                problems["path_mismatch"].append([cid, "seg", r.get("mask", "")])
    for cid in jl:
        if cid not in cases:
            problems["not_on_disk"].append(cid)
    summary = {k: len(v) for k, v in problems.items()}
    summary["cases_on_disk"] = len(cases)
    summary["jsonl_rows"] = len(jl)
    write_json(C.ROOT / "logs" / "brats_index_check.json", {"summary": summary, "problems": problems})
    log(f"brats index: {len(cases)} cases, check summary {summary}")
    return {"dataset": "brats", "classes": list(cfg.classes), "channels": list(cfg.channels), "cases": cases}


def _ct_min(path):
    img = nib.load(path)
    a = np.asanyarray(img.dataobj)
    sub = a[::4, ::4, ::2]
    return float(sub.min()), float(np.percentile(sub, 1))


def _amos_id(name):
    return int(re.findall(r"(\d+)", name)[-1])


def amos_extracted(root):
    root = Path(root)
    need = ["imagesTr", "labelsTr", "imagesVa", "labelsVa", "dataset.json"]
    return all((root / n).exists() for n in need)


def find_amos_root(cfg):
    root = Path(cfg.data_root)
    if amos_extracted(root):
        return root
    for sub in sorted(root.iterdir()) if root.exists() else []:
        if sub.is_dir() and amos_extracted(sub):
            return sub
    return None


def build_amos_index(cfg, log=print, workers=16):
    root = find_amos_root(cfg)
    if root is None:
        raise FileNotFoundError(f"AMOS not extracted under {cfg.data_root}")
    dj = read_json(root / "dataset.json")
    labels = {int(k): v for k, v in dj["labels"].items()}
    classes = [labels[k] for k in sorted(labels)]
    entries = []
    for split_key, img_dir, lab_dir in (("training", "imagesTr", "labelsTr"), ("validation", "imagesVa", "labelsVa")):
        for e in dj.get(split_key, []):
            name = Path(e["image"]).name.replace(".nii.gz", "")
            img = root / img_dir / f"{name}.nii.gz"
            lab = root / lab_dir / f"{name}.nii.gz"
            if img.exists() and lab.exists():
                entries.append((name, split_key, str(img), str(lab)))
    cutoff = int(cfg.ct_id_max)
    with ProcessPoolExecutor(workers) as ex:
        stats = list(ex.map(_ct_min, [e[2] for e in entries]))
    cases = {}
    disagreements = []
    for (name, sk, img, lab), (mn, p1) in zip(entries, stats):
        by_id = _amos_id(name) <= cutoff
        by_int = mn < float(cfg.ct_min_hu)
        if by_id != by_int:
            disagreements.append({"case": name, "id_says_ct": by_id, "min": mn, "p1": p1})
        if by_id and by_int:
            cases[name] = {"images": [img], "label": lab, "source": sk}
    modality = dj.get("modality", {})
    write_json(C.ROOT / "logs" / "amos_index_check.json", {
        "root": str(root), "ct_id_cutoff": cutoff, "dataset_json_modality": modality,
        "labelled_entries": len(entries), "ct_cases": len(cases), "disagreements": disagreements,
    })
    log(f"amos index: {len(cases)} labelled CT cases, {len(disagreements)} id/intensity disagreements")
    return {"dataset": "amos", "classes": classes, "channels": ["ct"], "cases": cases}


def build_pairs_index(ds, cfg, pairs, log=print):
    cases = {}
    missing = []
    for cid, img, lab in pairs:
        if Path(img).exists() and Path(lab).exists():
            cases[cid] = {"images": [str(img)], "label": str(lab), "source": "training"}
        else:
            missing.append(cid)
    log(f"{ds} index: {len(cases)} labelled CT cases, {len(missing)} missing")
    return {"dataset": ds, "classes": list(cfg.classes), "channels": ["ct"], "cases": cases}


def build_kits_index(cfg, log=print):
    root = Path(cfg.data_root)
    pairs = [(f.name[:-7], f, root / "segmentations" / f.name) for f in sorted((root / "images").glob("case_*.nii.gz"))]
    return build_pairs_index("kits", cfg, pairs, log)


def build_pancreas_index(cfg, log=print):
    root = Path(cfg.data_root)
    pairs = [(f.name[:-7], f, root / "labelsTr" / f.name) for f in sorted((root / "imagesTr").glob("pancreas_*.nii.gz"))]
    return build_pairs_index("pancreas", cfg, pairs, log)


def build_liver_index(cfg, log=print):
    root = Path(cfg.data_root)
    pairs = [(f.name[:-7], f, root / "labelsTr" / f.name) for f in sorted((root / "imagesTr").glob("liver_*.nii.gz"))]
    return build_pairs_index("liver", cfg, pairs, log)


def build_totalseg_index(cfg, log=print):
    import csv

    root = Path(cfg.data_root)
    with open(root / "meta.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    cases, missing = {}, []
    for r in rows:
        cid = r["image_id"]
        img, lab = root / cid / "ct.nii.gz", root / "labels_organs" / f"{cid}.nii.gz"
        if img.exists() and lab.exists():
            cases[cid] = {"images": [str(img)], "label": str(lab), "source": r["split"]}
        else:
            missing.append(cid)
    log(f"totalseg index: {len(cases)} labelled CT cases, {len(missing)} missing")
    return {"dataset": "totalseg", "classes": list(cfg.classes), "channels": ["ct"], "cases": cases}


def build_index(ds, cfg, force=False, log=print):
    p = cfg.paths["index"]
    if p.exists() and not force:
        return read_json(p)
    builders = {"brats": build_brats_index, "amos": build_amos_index, "kits": build_kits_index, "pancreas": build_pancreas_index,
                "totalseg": build_totalseg_index, "liver": build_liver_index}
    idx = builders[ds](cfg, log)
    write_json(p, idx)
    return idx


def load_index(ds, cfg):
    return read_json(cfg.paths["index"])


def class_names(ds, cfg, idx=None):
    if ds == "brats":
        return list(cfg.classes)
    idx = idx or load_index(ds, cfg)
    return list(idx["classes"])
