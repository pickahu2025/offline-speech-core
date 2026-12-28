from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier

from speechlab.common import HOP, SEC, save_json
from speechlab.comparison import partition_id
from speechlab.context20 import AFTER, Selector, descriptors, features
from speechlab.dataset import load_audio, split
from speechlab.splits import training_rows
from qa.compare_dev import DEV, require


def examples(rows, folder):
    rng = np.random.default_rng(2020)
    for row in sorted(rows, key=lambda x: x["id"]):
        if row["kind"] not in ("sentence", "command"):
            continue
        start = float(row["speech_start_s"])
        stop = float(row["speech_end_s"])
        if stop - start < 0.7:
            continue
        x = load_audio(folder / "mic" / (row["id"] + ".wav"))
        d = descriptors(x[: len(x) // HOP * HOP, 1:])
        for delay in rng.uniform(-0.2, 0.55, size=16):
            cut = round((start + delay) / SEC)
            if 0 < cut <= len(d) - AFTER and cut * SEC + 0.12 < stop:
                yield features(d, cut), cut * SEC - start > 0.04


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    folder = args.task / "data/dev"
    train, valid = split(
        training_rows(folder, Path("models/speechocean_train.txt")), 51, 0.15
    )
    require(partition_id(valid) == DEV and len(train) == 1210, "Unexpected split")
    x, y = map(np.asarray, zip(*examples(train, folder), strict=True))
    mean = x.mean(0, dtype="d").astype("f")
    scale = x.std(0, dtype="d").clip(0.1).astype("f")
    z = np.clip((x - mean) / scale, -5, 5)
    model = MLPClassifier(
        hidden_layer_sizes=(64, 24),
        batch_size=128,
        alpha=0.15,
        max_iter=45,
        random_state=2020,
    )
    model.fit(z, y)
    params = {"mean": mean, "scale": scale}
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_, strict=True)):
        params.update({f"w{i}": w, f"b{i}": b})
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out, **params)
    selector = Selector(args.out, "adaptive")
    diff = abs(
        model.predict_proba(z[:128])[:, 1] - [selector.score(v) for v in x[:128]]
    )
    require(diff.max() < 1e-4, "Invalid export")
    save_json(
        args.report,
        {
            "sha256": selector.fingerprint,
            "train": partition_id(train),
            "validation": DEV,
            "windows": len(y),
            "positive": int(y.sum()),
            "max_error": float(diff.max()),
            "iterations": model.n_iter_,
            "loss": float(model.loss_),
        },
    )
    print(args.report.read_text())


if __name__ == "__main__":
    main()
