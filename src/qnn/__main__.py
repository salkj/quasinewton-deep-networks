"""Command line: ``python -m qnn run CONFIG`` and ``python -m qnn report RUN_DIR``."""

from __future__ import annotations

import argparse
import sys

import yaml

from .experiment import run_config
from .report import report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="qnn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run every (model, optimiser, seed) in a YAML config")
    r.add_argument("config")
    r.add_argument("--out", default="results")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    p = sub.add_parser("report", help="summarise and plot a finished run directory")
    p.add_argument("run_dir")
    args = ap.parse_args(argv)

    if args.cmd == "run":
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh)
        if args.seeds:
            cfg["seeds"] = args.seeds
        path = run_config(cfg, args.out, args.workers)
        print(f"wrote {path}")
        print(f"wrote {report(path.parent)}")
    else:
        print(f"wrote {report(args.run_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
