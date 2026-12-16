import sys

from scout import config as C
from scout.data.index import load_index
from scout.data.splits import load_splits
from scout.eval.kits_official import kits_table
from scout.eval.metrics import tag_dir


def evaluate_hec(ds, tags, split="test", workers=16, log=print):
    cfg = C.load(ds)
    idx = load_index(ds, cfg)
    ids = load_splits(ds, cfg)[split]
    suffix = "" if split == "test" else f"_{split}"
    for tag in tags:
        pred = tag_dir(ds, tag) / ("predictions" if split == "test" else f"predictions_{split}")
        if not all((pred / f"{c}.nii.gz").exists() for c in ids):
            log(f"hec {ds}/{tag}: predictions incomplete, skipped")
            continue
        df = kits_table([(c, pred / f"{c}.nii.gz", idx["cases"][c]["label"]) for c in ids], workers)
        df.to_csv(tag_dir(ds, tag) / f"metrics_hec{suffix}.csv", index=False)
        m = df.groupby("class")[["dice", "sd"]].mean()
        log(f"hec {ds}/{tag}: " + ", ".join(f"{k} Dice {r.dice:.4f} SD {r.sd:.4f}" for k, r in m.iterrows())
            + f"; KiTS Dice {m.dice.mean():.4f} SD {m.sd.mean():.4f}")


if __name__ == "__main__":
    evaluate_hec(sys.argv[1], sys.argv[2:])
