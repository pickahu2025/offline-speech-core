from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from speechlab.offline import isolate


def init(models, folder):
    global encoder, detector, root
    import numpy as np

    from speechlab.preview import PreviewEncoder
    from speechlab.runtime import Detector

    root = folder
    encoder = PreviewEncoder(models)
    with np.load(models / "frontend.npz", allow_pickle=False) as state:
        detector = Detector(models, state["echo"])


def views(item):
    import numpy as np
    from scipy.signal import resample_poly

    from speechlab.common import HOP, SEC
    from speechlab.dataset import load_audio, read_background

    row, seed = item
    rng = np.random.default_rng(seed)
    raw = load_audio(root / "data/dev/mic" / (row["id"] + ".wav"))
    first = round(float(row["speech_start_s"] or 0.35) / SEC)
    last = round(float(row["speech_end_s"] or 1.25) / SEC)
    command = row["kind"] == "command"

    def clean(signal):
        stream = detector.stream()
        signal = np.pad(signal, ((0, (-len(signal)) % HOP), (0, 0)))
        return np.concatenate(
            [
                stream.push(block).audio
                for block in signal[: (last + 18) * HOP].reshape(-1, HOP, 6)
            ]
        )

    def encode(audio, start, end, speed=100):
        x = audio[max(0, first - start) * HOP : (last + end) * HOP]
        if speed != 100:
            x = resample_poly(x, 100, speed)
        stream = encoder.stream()
        stream.push(x)
        return stream.finish()

    audio = clean(raw)
    outputs = [encode(audio, 10, 15)]
    if command:
        for low, high in ((87, 100), (100, 115)):
            outputs.append(
                encode(
                    audio,
                    int(rng.integers(2, 15)),
                    int(rng.integers(7, 18)),
                    int(rng.integers(low, high)),
                )
            )
        if row["condition"] == "quiet":
            for _ in range(4):
                data = read_background(root / "robot_dev", len(raw), rng)
                data[:, 1:5] = np.clip(
                    data[:, 1:5] + raw[:, 1:5] * rng.uniform(0.5, 1.5), -1, 1
                )
                outputs.append(
                    encode(
                        clean(data), int(rng.integers(4, 14)), int(rng.integers(9, 18))
                    )
                )
    return outputs


def train(task, models, out, jobs):
    from collections import Counter

    import numpy as np

    from speechlab.common import save_json
    from speechlab.comparison import partition_id
    from speechlab.dataset import split
    from speechlab.fit_router import linear_classifier
    from speechlab.recognition import ZIPFORMER, stops
    from speechlab.router import digest
    from speechlab.splits import training_rows

    tr, va = split(
        training_rows(task / "data/dev", models / "speechocean_train.txt"), 51, 0.15
    )
    if (
        len(tr) != 1210
        or partition_id(va)
        != "a0bbbca6cb05347e2dda59578f69f0699b61fe14c03be029f0d5ff0db2037834"
    ):
        raise ValueError("Unexpected split")

    def label(row):
        return row["text"].lower().strip() if row["kind"] == "command" else "other"

    counts = Counter(map(label, tr))
    labels = ("other", *sorted(k for k, v in counts.items() if k != "other" and v >= 3))
    x, y, z = [], [], []
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(models, task)) as pool:
        items = [(r, i + 721) for i, r in enumerate(tr)]
        for i, (row, features) in enumerate(
            zip(tr, pool.map(views, items, chunksize=4), strict=True)
        ):
            target = label(row)
            x.extend(features)
            y.extend([labels.index(target) if target in labels else 0] * len(features))
            z.extend([{"en": 1, "ru": 0}.get(row["lang"], -1)] * len(features))
            if (i + 1) % 100 == 0:
                print(i + 1, len(x), flush=True)
    x = np.asarray(x, dtype="f")
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.01)
    design = np.column_stack((np.clip((x - mean) / scale, -6, 6), np.ones(len(x))))
    command = linear_classifier(
        design, np.array(y), len(labels), 55, ftol=1e-6, maxiter=1200
    )
    language = linear_classifier(design, np.array(z), 2, 100, ftol=1e-6, maxiter=1200)
    binary = linear_classifier(
        design,
        np.array([int(bool(stops(labels[j]))) for j in y]),
        2,
        80,
        ftol=1e-6,
        maxiter=1200,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            encoder=digest(models / ZIPFORMER / "encoder.int8.onnx"),
            labels=labels,
            mean=mean,
            scale=scale,
            command=command,
            language=language,
            binary=binary,
        )
    save_json(
        out.with_suffix(".json"),
        {
            "split": partition_id(va),
            "examples": len(tr),
            "features": len(x),
            "classes": dict(zip(labels, np.bincount(y).tolist(), strict=True)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("runs/preview.npz"))
    args = parser.parse_args()
    isolate()
    train(args.task, args.models, args.out, args.jobs)
