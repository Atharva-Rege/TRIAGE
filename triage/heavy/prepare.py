"""nnU-Net v2 raw dataset and fold-0 split for a heavy model, built from the case index and splits/<ds>.json.

The heavy runner reads the raw images from <work>/data/<kind>/raw/<DatasetXXX>/imagesTr (train + val) and imagesTs (test), the plans
and per-case properties from <work>/data/<kind>/preprocessed/<DatasetXXX>, and the model from <work>/data/<kind>/results/<DatasetXXX>.
Images are symlinked, not copied. Run in the heavy model's environment (nnunetv2 is needed for dataset.json):
  envs/nnunet/bin/python -m triage.heavy.prepare prepare amos nnunet     # raw dataset (kind: nnunet | umamba)
  ... nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres ...               # see README
  envs/nnunet/bin/python -m triage.heavy.prepare splits amos nnunet      # splits_final.json = our train / val (fold 0)
"""
import json
import os
import sys
from pathlib import Path

from scout import config as C
from scout.data.index import load_index
from scout.data.splits import load_splits


def nnunet_job(ds, kind):
    cfg = C.load(ds)
    split, idx = load_splits(ds, cfg), load_index(ds, cfg)
    b = C.load_baselines()[kind]
    work = C.paths(ds)[kind]
    ids = split["train"] + split["val"] + split["test"]
    job = {"dataset_name": b.dataset_names[ds], "dataset_id": int(b.dataset_ids[ds]), "raw": str(work / "raw"), "preprocessed": str(work / "preprocessed"),
           "train": split["train"], "val": split["val"], "test": split["test"], "cases": {c: idx["cases"][c] for c in ids}}
    if ds == "brats":
        job["channel_names"] = {"0": "T1C", "1": "T1", "2": "T2F", "3": "T2W"}
        job["labels"] = {"background": 0, "whole tumor": [1, 2, 3], "tumor core": [1, 3], "enhancing tumor": [3]}
        job["regions_class_order"] = [2, 1, 3]
    else:
        job["channel_names"] = {"0": "CT"}
        job["labels"] = {n: i for i, n in enumerate(idx["classes"])}
        job["reader"] = "NibabelIOWithReorient"
    return job


def link(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if os.path.realpath(dst) == os.path.realpath(src):
            return
        dst.unlink()
    os.symlink(src, dst)


def prepare(job):
    from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

    out = Path(job["raw"]) / job["dataset_name"]
    tr_ids = job["train"] + job["val"]
    for cid in tr_ids:
        c = job["cases"][cid]
        for i, p in enumerate(c["images"]):
            link(p, out / "imagesTr" / f"{cid}_{i:04d}.nii.gz")
        link(c["label"], out / "labelsTr" / f"{cid}.nii.gz")
    for cid in job["test"]:
        c = job["cases"][cid]
        for i, p in enumerate(c["images"]):
            link(p, out / "imagesTs" / f"{cid}_{i:04d}.nii.gz")
    labels = {k: (tuple(v) if isinstance(v, list) else v) for k, v in job["labels"].items()}
    kw = {}
    if job.get("regions_class_order"):
        kw["regions_class_order"] = tuple(job["regions_class_order"])
    if job.get("reader"):
        kw["overwrite_image_reader_writer"] = job["reader"]
    generate_dataset_json(output_folder=str(out), channel_names={int(k): v for k, v in job["channel_names"].items()}, labels=labels,
                          num_training_cases=len(tr_ids), file_ending=".nii.gz", dataset_name=job["dataset_name"], **kw)
    print(f"prepared {out} with {len(tr_ids)} training and {len(job['test'])} test cases")


def write_splits(job):
    pre = Path(job["preprocessed"]) / job["dataset_name"]
    pre.mkdir(parents=True, exist_ok=True)
    with open(pre / "splits_final.json", "w") as f:
        json.dump([{"train": job["train"], "val": job["val"]}], f, indent=1)
    print(f"wrote {pre / 'splits_final.json'}")


if __name__ == "__main__":
    what, ds = sys.argv[1], sys.argv[2]
    kind = sys.argv[3] if len(sys.argv) > 3 else "nnunet"
    {"prepare": prepare, "splits": write_splits}[what](nnunet_job(ds, kind))
