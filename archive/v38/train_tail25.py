from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from speechlab.common import HOP, SEC, save_json
from speechlab.dataset import load_audio, split
from speechlab.splits import training_rows
from speechlab.tail25 import HISTORY, Tail, describe, project
from qa.compare_dev import DEV, check_split, reference
from qa.ledger20 import file_hash


def frames(data):
    n = len(data) // HOP
    return data[: n * HOP].reshape(-1, HOP, 6)


def windows(blocks):
    f = project(blocks)
    h = np.lib.stride_tricks.sliding_window_view(f, HISTORY, axis=0).swapaxes(-1, -2)
    return describe(h)


def export(model, path):
    arrays = {
        k: np.zeros(
            (model.n_iter_, 31), dtype="i4" if k in ("index", "left", "right") else "f8"
        )
        for k in ("index", "left", "right", "threshold", "value")
    }
    for i, (tree,) in enumerate(model._predictors):
        for j, node in enumerate(tree.nodes):
            if node["is_leaf"]:
                arrays["left"][i, j] = arrays["right"][i, j] = j
                arrays["value"][i, j] = node["value"]
            else:
                arrays["left"][i, j] = node["left"]
                arrays["right"][i, j] = node["right"]
                arrays["index"][i, j] = node["feature_idx"]
                arrays["threshold"][i, j] = node["num_threshold"]
    np.savez_compressed(path, **arrays, bias=model._baseline_prediction.item())


def fit(task, out):
    from sklearn.ensemble import HistGradientBoostingClassifier

    reference(task)
    folder = task / "data/dev"
    train, valid = split(
        training_rows(folder, Path("models/speechocean_train.txt")), 51, 0.15
    )
    check_split({r["id"] for r in valid}, 214, DEV)
    if len(train) != 1210:
        raise ValueError("Unexpected training size")
    X, Y = [], []
    for r in train:
        if r["kind"] != "sentence" or r["condition"].startswith("echo"):
            continue
        blocks = frames(load_audio(folder / "mic" / (r["id"] + ".wav")))
        x = windows(blocks)
        t = np.arange(HISTORY, len(blocks) + 1) * SEC
        end = float(r["speech_end_s"])
        good = (t > float(r["speech_start_s"]) + 0.48) & ((t < end) | (t >= end + 0.16))
        X.append(x[good])
        Y.append(t[good] >= end + 0.16)
    features, target = np.concatenate(X), np.concatenate(Y)
    model = HistGradientBoostingClassifier(
        max_depth=4,
        max_iter=90,
        min_samples_leaf=40,
        random_state=25,
        early_stopping=False,
        l2_regularization=1,
    ).fit(features, target)
    export(model, out)
    delta = float(
        np.abs(model.predict_proba(features)[:, 1] - Tail(out).predict(features)).max()
    )
    if delta > 1e-6:
        raise ValueError("Export mismatch")
    return {
        "files": len(X),
        "windows": len(features),
        "positive": int(target.sum()),
        "max_error": delta,
        "sha256": file_hash(out),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    save_json(
        Path("validation/v25/fit-tail.json"), fit(args.task, Path("models/tail25.npz"))
    )
