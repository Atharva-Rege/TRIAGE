"""Upload the TRIAGE weights to a Hugging Face model repository.

Expected staging layout (any subset; files outside these patterns are refused):
  scout/<ds>/best.pt                    scout checkpoint (runs/<ds>/scout/best.pt)
  scout/<ds>/temperature.json           fitted temperature (runs/<ds>/temperature/temperature.json)
  scout/<ds>/norm.json                  CT intensity normalisation of the scout's training split (data/scout/<ds>/norm.json; CT datasets)
  locks/*.json                          lock files (results/triage/lock.json, results/triage/locks/*.json)
  fit/<ds>/...                          fit outputs the locks hash (results/triage/<ds>/{fit,fit12,fit13,sim}/<heavy>/...)
  heavy/<ds>/<model>/...                heavy-model folders (plans.json, dataset.json, fold_0/checkpoint_final.pth, recipe)
  README.md                             model card (defaults to hf/README.md of this repository)

The token is read from the HF_TOKEN environment variable or from the cached `hf auth login`; it is never stored here.
  python tools/upload_weights.py <staging_dir> [--repo HF_USER/TRIAGE] [--private] [--dry-run]
A SHA256SUMS file is written into the staging folder, uploaded with the weights and printed.
Check the folder first with `python tools/check_release.py <staging_dir>` (layout of configs/release_points.yaml, locks, checksums).
"""
import argparse
import fnmatch
import hashlib
import os
import shutil
import sys
from pathlib import Path

DS = ("amos", "brats", "kits", "pancreas", "totalseg", "liver")
PATTERNS = ("scout/*/best.pt", "scout/*/temperature.json", "scout/*/norm.json", "locks/*.json", "fit/*/*", "heavy/*/*/*", "README.md", "SHA256SUMS")
CARD = Path(__file__).resolve().parents[1] / "hf" / "README.md"


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def collect(root):
    files, refused = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in PATTERNS):
            parts = rel.split("/")
            if parts[0] in ("scout", "fit", "heavy") and parts[1] not in DS:
                refused.append(rel)
            else:
                files.append(rel)
        else:
            refused.append(rel)
    return files, refused


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("staging", type=Path)
    ap.add_argument("--repo", default="HF_USER/TRIAGE")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="check the layout and write SHA256SUMS without uploading")
    ap.add_argument("--message", default="Upload TRIAGE weights")
    a = ap.parse_args(argv)
    root = a.staging.resolve()
    if not root.is_dir():
        sys.exit(f"staging folder {root} does not exist")
    if not (root / "README.md").exists() and CARD.exists():
        shutil.copy2(CARD, root / "README.md")
    files, refused = collect(root)
    if refused:
        sys.exit("files outside the expected layout (move or delete them first):\n  " + "\n  ".join(refused))
    payload = [f for f in files if f != "SHA256SUMS"]
    if not any(f.startswith("scout/") for f in payload):
        print("warning: no scout checkpoints in the staging folder", file=sys.stderr)
    sums = "".join(f"{sha256(root / f)}  {f}\n" for f in payload)
    (root / "SHA256SUMS").write_text(sums)
    print(sums, end="")
    print(f"{len(payload)} files, {sum((root / f).stat().st_size for f in payload) / 2**30:.2f} GiB")
    if a.dry_run:
        print("dry run: nothing uploaded")
        return 0
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)  # None: use the cached login
    api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
    api.upload_folder(folder_path=str(root), repo_id=a.repo, repo_type="model", commit_message=a.message,
                      allow_patterns=payload + ["SHA256SUMS"])
    print(f"uploaded to https://huggingface.co/{a.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
