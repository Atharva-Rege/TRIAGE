"""Run a project module with `python -I` (isolated: no cwd / PYTHONPATH on sys.path) while reading untrusted external data.
Usage: <env>/bin/python -I scripts/ext_launch.py <module> [args...]  (2026-11-25 external FLARE22 test)"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)
