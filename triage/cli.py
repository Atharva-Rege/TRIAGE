import argparse
import os
import sys
import time

DS = ["amos", "brats", "kits", "pancreas", "totalseg", "liver"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parser():
    p = argparse.ArgumentParser(prog="triage")
    p.add_argument("--gpu", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inventory")
    s.add_argument("--ds", required=True, choices=DS)
    s = sub.add_parser("sim")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--heavy", required=True)
    s.add_argument("--cases", nargs="*", default=None)
    s.add_argument("--workers", type=int, default=None)
    s = sub.add_parser("light")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--variant", default="mamba")
    s.add_argument("--split", default="test", choices=["val", "test"])
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("heavy-reproduce")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--heavy", required=True)
    s.add_argument("--cases", type=int, default=None)
    s.add_argument("--device", type=int, default=None)
    s = sub.add_parser("run")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--heavy", required=True)
    s.add_argument("--cases", type=int, default=None)
    s.add_argument("--device", type=int, default=None)
    s.add_argument("--tag", default="e2e")
    s = sub.add_parser("fit")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--heavy", required=True)
    s.add_argument("--cases", type=int, default=None)
    s.add_argument("--device", type=int, default=None)
    s.add_argument("--select-only", action="store_true")
    s = sub.add_parser("lock")
    s.add_argument("--force", action="store_true")
    s.add_argument("--ds", default=None, choices=DS)
    s.add_argument("--heavy", default=None)
    s = sub.add_parser("test")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--heavy", required=True)
    s.add_argument("--cases", type=int, default=None)
    s.add_argument("--device", type=int, default=None)
    s = sub.add_parser("test-match")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--heavy", required=True)
    s.add_argument("--router", required=True, choices=["entropy", "roi", "roi_full", "lc", "fg", "random"])
    s.add_argument("--cases", type=int, default=None)
    s.add_argument("--device", type=int, default=None)
    s = sub.add_parser("test-grid")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--heavy", required=True)
    s.add_argument("--device", type=int, default=None)
    s = sub.add_parser("test-report")
    s.add_argument("--ds", required=True, choices=DS)
    s = sub.add_parser("oof")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--fold", type=int, default=None)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("timing")
    s.add_argument("--ds", required=True, choices=DS)
    s.add_argument("--methods", nargs="*", default=None)
    s.add_argument("--tta", type=int, nargs="*", default=None)
    s.add_argument("--steps", type=float, nargs="*", default=None)
    s.add_argument("--repeats", type=int, default=None)
    s.add_argument("--dry-run", action="store_true")
    return p


def heavies(ds):
    from triage import config as T

    return list(T.load(ds).triage.heavies)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.cmd == "inventory":
        from triage.inventory import inventory

        inventory(a.ds, log)
    elif a.cmd == "sim":
        from triage.sim import print_summary, run_sim

        print_summary(run_sim(a.ds, a.heavy, log, a.cases, a.workers), log)
    elif a.cmd == "light":
        from triage.light import run_light

        run_light(a.ds, a.variant, a.split, a.force, log)
    elif a.cmd == "heavy-reproduce":
        from triage.heavy.run import reproduce

        reproduce(a.ds, a.heavy, a.cases, a.device, log)
    elif a.cmd == "run":
        from triage.pipeline import run_val

        run_val(a.ds, a.heavy, a.cases, a.device, a.tag, log)
    elif a.cmd == "fit":
        from triage.fit import run_fit

        run_fit(a.ds, a.heavy, a.cases, a.device, a.select_only, log)
    elif a.cmd == "lock":
        from triage.lock import lock

        lock(a.force, log, a.ds, a.heavy)
    elif a.cmd == "test":
        from triage.test import run_test

        run_test(a.ds, a.heavy, a.cases, a.device, log)
    elif a.cmd == "test-match":
        from triage.test import run_match

        run_match(a.ds, a.heavy, a.router, a.cases, a.device, log)
    elif a.cmd == "test-grid":
        from triage.test import run_grid_counts

        run_grid_counts(a.ds, a.heavy, a.device, log)
    elif a.cmd == "test-report":
        from triage.knobs import register_test
        from triage.test import report, summarize_test, test_dir

        register_test(a.ds, log)
        for h in heavies(a.ds):
            if (test_dir(a.ds, h) / "test_rows_windows.jsonl").exists():
                summarize_test(a.ds, h, log)
        report(a.ds, log)
    elif a.cmd == "oof":
        from triage.oof import run_oof

        run_oof(a.ds, a.fold, a.force, log)
    elif a.cmd == "timing":
        from triage.timing.harness import run_timing

        run_timing(a.ds, a.methods, a.dry_run, log, ttas_only=a.tta, repeats=a.repeats, steps=a.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
