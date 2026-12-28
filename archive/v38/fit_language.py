from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.offline import isolate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--sentence-models", type=Path, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6:
        parser.error("Expected 1..6 extraction workers")
    isolate()
    from speechlab.common import save_json
    from speechlab.fit_language import extract

    args.out.mkdir(exist_ok=False, parents=True)
    samples = extract(args.models, args.sentence_models, args.task, args.jobs)
    import torch

    from speechlab.language_training import train

    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    print("Training on", device, flush=True)
    history = train(samples, args.out, device)
    save_json(args.out / "history.json", history)


if __name__ == "__main__":
    main()
