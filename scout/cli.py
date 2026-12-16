import argparse
import os
import sys
import time


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parser():
    p = argparse.ArgumentParser(prog="scout")
    p.add_argument("--gpu", default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def ds_cmd(name):
        s = sub.add_parser(name)
        s.add_argument("--ds", required=True, choices=["amos", "brats", "kits", "pancreas", "totalseg", "liver"])
        return s

    ds_cmd("index")
    ds_cmd("make-splits")
    s = ds_cmd("preprocess")
    s.add_argument("--workers", type=int, default=None)
    for name in ("train-scout", "predict-scout", "calibrate-temperature"):
        s = ds_cmd(name)
        s.add_argument("--conv", action="store_true")
        s.add_argument("--variant", default=None)
    s = ds_cmd("evaluate")
    s.add_argument("--tags", nargs="*", default=None)
    s.add_argument("--workers", type=int, default=16)
    ds_cmd("list-tags")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.smoke:
        os.environ["SCOUT_SMOKE"] = "1"
    from scout import config as C

    variant = getattr(args, "variant", None) or ("conv" if getattr(args, "conv", False) else "mamba")
    cmd = args.cmd
    if cmd == "index":
        from scout.data.index import build_index

        build_index(args.ds, C.load(args.ds), args.force, log)
    elif cmd == "make-splits":
        from scout.data.index import build_index
        from scout.data.splits import make_splits

        cfg = C.load(args.ds)
        make_splits(args.ds, build_index(args.ds, cfg, False, log), cfg, log)
    elif cmd == "preprocess":
        run_preprocess(args, C)
    elif cmd == "train-scout":
        from scout.train.train_scout import train_scout

        train_scout(args.ds, variant, "cuda", args.force, log)
    elif cmd == "predict-scout":
        from scout.train.temperature import predict_scout

        predict_scout(args.ds, variant, "cuda", args.force, log=log)
    elif cmd == "calibrate-temperature":
        from scout.train.temperature import calibrate_temperature

        calibrate_temperature(args.ds, variant, "cuda", args.force, log)
    elif cmd == "evaluate":
        from scout.eval.metrics import evaluate

        tags = args.tags or C.expand_tags(args.ds)
        evaluate(args.ds, tags, args.workers, log, args.force)
    elif cmd == "list-tags":
        for t in C.expand_tags(args.ds):
            print(t)
    return 0


def run_preprocess(args, C):
    from scout.data.index import build_index
    from scout.data.preprocess import compute_norm, preprocess_all
    from scout.data.splits import load_splits, make_splits
    from scout.timing import stage_guard, write_done

    cfg = C.load(args.ds)
    idx = build_index(args.ds, cfg, False, log)
    make_splits(args.ds, idx, cfg, log)
    split = load_splits(args.ds, cfg)
    stage_cfg = {"stage": "preprocess", "grids": cfg.grids, "ids": split}
    out = cfg.paths["pre"]
    if stage_guard(out, stage_cfg, args.force, log):
        return
    t0 = time.time()
    norm = compute_norm(args.ds, idx, split, cfg, log=log)
    preprocess_all(args.ds, idx, split, cfg, norm, args.workers, log)
    write_done(out, stage_cfg, {"seconds": time.time() - t0})
    log(f"preprocessed {args.ds}")


if __name__ == "__main__":
    sys.exit(main())
