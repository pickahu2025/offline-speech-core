from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from speechlab.offline import isolate


def init(models, folder):
    global detector, encoder, mic
    import numpy as np

    from speechlab.recognition import RussianCTC
    from speechlab.router import GRAPH
    from speechlab.runtime import Detector

    mic = folder / "mic"
    with np.load(models / "frontend.npz", allow_pickle=False) as d:
        detector = Detector(models, d["echo"])
    encoder = RussianCTC(models / GRAPH, threads=1)


def encode(item):
    import numpy as np
    from scipy.signal import resample_poly

    from speechlab.common import SEC
    from speechlab.frontend import blocks
    from speechlab.intents import describe

    row, seed = item
    stream = detector.stream()
    begin = max(0, round(float(row["speech_start_s"] or 0) / SEC) - 10)
    finish = min(begin + 99, round(float(row["speech_end_s"] or 1) / SEC) + 31)
    frames = []
    for i, (x, _) in enumerate(blocks(mic / (row["id"] + ".wav"))):
        if i >= finish:
            break
        a = stream.push(x).audio
        if i >= begin:
            frames.append(a)
    rng = np.random.default_rng(seed)
    variants = [np.concatenate(frames)]
    if row["kind"] == "command":
        for low, high in [(89, 98), (102, 111)]:
            tail = int(rng.integers(1, 16))
            x = np.concatenate(frames[int(rng.integers(0, 6)) : -tail])
            variants.append(resample_poly(x, 100, int(rng.integers(low, high))))
    return [describe(encoder.infer(x)) for x in variants]


def train(task, models, target, jobs):
    from collections import Counter

    import numpy as np

    from speechlab.common import save_json
    from speechlab.comparison import partition_id
    from speechlab.dataset import split
    from speechlab.fit_router import linear_classifier
    from speechlab.splits import training_rows

    folder = task / "data/dev"
    tr, va = split(training_rows(folder, models / "speechocean_train.txt"), 51, 0.15)
    if (
        partition_id(va)
        != "a0bbbca6cb05347e2dda59578f69f0699b61fe14c03be029f0d5ff0db2037834"
        or len(tr) != 1210
    ):
        raise ValueError("Unexpected split")

    def label(row):
        return row["text"].strip().lower() if row["kind"] == "command" else "other"

    counts = Counter(map(label, tr))
    labels = ("other", *sorted(k for k, v in counts.items() if k != "other" and v >= 4))
    rng = np.random.default_rng(51)
    samples = [r for r in tr if r["kind"] == "command" or rng.random() < 0.28]
    print("Training clips", len(samples), "classes", len(labels), flush=True)
    x, y = [], []
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(models, folder)) as pool:
        items = [(r, i + 51) for i, r in enumerate(samples)]
        for i, (r, views) in enumerate(
            zip(samples, pool.map(encode, items, chunksize=3), strict=True)
        ):
            key = label(r)
            x.extend(views)
            y.extend([labels.index(key) if key in labels else 0] * len(views))
            if (i + 1) % 50 == 0:
                print(i + 1, len(x), flush=True)
    x = np.asarray(x)
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.01)
    vector = np.column_stack([np.clip((x - mean) / scale, -6, 6), np.ones(len(x))])
    weights = linear_classifier(vector, np.array(y), len(labels), 65)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as file:
        np.savez_compressed(
            file, labels=labels, mean=mean, scale=scale, weights=weights
        )
    save_json(
        target.with_suffix(".json"),
        {
            "split": partition_id(va),
            "samples": len(samples),
            "features": len(x),
            "counts": dict(zip(labels, np.bincount(y).tolist(), strict=True)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("runs/intents.npz"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    isolate()
    train(args.task, args.models, args.out, args.jobs)
