from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.offline import isolate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    parser.add_argument("--out", type=Path, default=Path("runs/boundary"))
    args = parser.parse_args()
    isolate()
    from speechlab.boundary_train import fit

    fit(args.task, args.models, args.out)


if __name__ == "__main__":
    main()
