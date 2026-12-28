from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.offline import isolate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("runs/duplex"))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()
    isolate()
    from speechlab.duplex_train import train

    train(args.task, args.models, args.out, args.jobs, args.epochs)
