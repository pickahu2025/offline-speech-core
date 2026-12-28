from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from speechlab.common import save_json
from speechlab.comparison import partition_id
from speechlab.dataset import split
from speechlab.offline import isolate
from speechlab.router import digest
from speechlab.splits import training_rows
from speechlab.wiener import covariance
from qa.compare_dev import DEV, require


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    isolate()
    task = args.task
    data = task / "data/dev"
    robot = task / "robot_dev"
    train, val = split(
        training_rows(data, args.models / "speechocean_train.txt"), 51, 0.15
    )
    require(partition_id(val) == DEV and len(train) == 1210, "Split mismatch")
    speech = sorted(
        data / "mic" / (r["id"] + ".wav")
        for r in train
        if r["condition"] == "quiet" and r["kind"] in {"sentence", "command"}
    )
    groups = {
        "near": speech,
        "motor": sorted((robot / "motors").glob("*.wav")),
        "echo": [robot / f"rec_v{v}.wav" for v in (60, 100)],
    }
    matrices = {}
    for key, paths in groups.items():
        print(key, len(paths), flush=True)

        def unit(c):
            return c / c[:, :4, :4].trace(axis1=1, axis2=2).real.mean()

        matrices[key] = (
            unit(covariance(paths))
            if key == "near"
            else np.mean([unit(covariance([p])) for p in paths], axis=0)
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **matrices)
    save_json(
        args.out.with_suffix(".json"),
        {
            "dev": DEV,
            "train": partition_id(train),
            "counts": {k: len(v) for k, v in groups.items()},
            "calibration": digest(args.out),
        },
    )


if __name__ == "__main__":
    main()
