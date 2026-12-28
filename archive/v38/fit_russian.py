from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.offline import isolate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("runs/ru"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--stage", choices=["prepare", "fit", "calibrate", "all"], default="all"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    isolate()
    if args.stage in ("prepare", "all"):
        from speechlab.fit_russian import prepare

        prepare(args.task, args.models, args.out, args.jobs)
    if args.stage in ("fit", "all"):
        from speechlab.fit_russian import fit

        fit(args.out, args.models)
    if args.stage in ("calibrate", "all"):
        from speechlab.fit_russian import calibrate

        calibrate(args.out, args.models)


if __name__ == "__main__":
    main()
