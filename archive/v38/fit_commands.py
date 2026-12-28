from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from speechlab.evidence import key
from speechlab.offline import isolate

LABELS = ("other", "noise", "да", "нет", "yes", "no", "стой", "хватит", "stop")


def command_label(row):
    if row["kind"] in {"background_only", "echo_only"}:
        return "noise"
    word = key(row["keyword"])
    return word if row["kind"] == "command" and word in LABELS[2:] else "other"


def setup(task, models):
    global root, detector, encoder
    import numpy as np

    from speechlab.recognition import RussianCTC
    from speechlab.router import GRAPH
    from speechlab.runtime import Detector

    root = task
    with np.load(models / "frontend.npz", allow_pickle=False) as data:
        detector = Detector(models, data["echo"])
    encoder = RussianCTC(models / GRAPH, threads=1)


def example(item):
    import numpy as np
    from scipy.signal import resample_poly

    from speechlab.common import HOP, RATE
    from speechlab.dataset import augment, load_audio
    from speechlab.router import summarize

    row, seed = item
    audio = load_audio(root / "data/dev/mic" / (row["id"] + ".wav"))
    label = command_label(row)
    noise = label == "noise"
    rng = np.random.default_rng(seed)
    speed, shift = 1.0, 0.0
    if seed and row["condition"] == "quiet":
        audio, _, speed, shift = augment(audio, root / "robot_dev", rng)
    elif seed:
        denominator = int(rng.integers(88, 113))
        speed = 100 / denominator
        audio = resample_poly(audio, 100, denominator, axis=0)
        audio = np.clip(audio * 10 ** rng.uniform(-0.4, 0.1), -1, 1)
    start = float(row["speech_start_s"] or 0) * speed + shift
    stop = float(row["speech_end_s"] or 0) * speed + shift
    left = max(
        0, round(start * RATE / HOP) - (int(rng.integers(6, 18)) if seed else 12)
    )
    right = min(
        left + 100,
        round(stop * RATE / HOP) + (int(rng.integers(7, 22)) if seed else 14),
    )
    if noise:
        left = max(0, len(audio) // HOP // 2 - 25)
        right = left + 50
    stream = detector.stream()
    frames = []
    for i, block in enumerate(
        audio[: (len(audio) // HOP) * HOP].reshape(-1, HOP, 6)[:right]
    ):
        rec = stream.push(block)
        if i >= left:
            frames.append(rec.audio)
    if not frames:
        raise ValueError("Empty crop during command training")
    return summarize(encoder.infer(np.concatenate(frames))), LABELS.index(label)


def train(task, models, target, jobs):
    import numpy as np

    from speechlab.dataset import split
    from speechlab.fit_router import linear_classifier
    from speechlab.splits import training_rows

    rows = training_rows(task / "data/dev", models / "speechocean_train.txt")
    train_rows, valid = split(rows, 51, 0.15)
    tasks = [(r, 0) for r in train_rows]
    for row in train_rows:
        if command_label(row) in LABELS[2:]:
            copies = 4 if row["condition"] == "quiet" else 2
            tasks.extend((row, 10000 + len(tasks) + i) for i in range(copies))
    results = []
    print(
        len(train_rows),
        "training",
        len(valid),
        "held out",
        len(tasks),
        "crops",
        flush=True,
    )
    with ProcessPoolExecutor(jobs, initializer=setup, initargs=(task, models)) as pool:
        for i, sample in enumerate(pool.map(example, tasks, chunksize=4), 1):
            results.append(sample)
            if i % 100 == 0:
                print(i, len(tasks), flush=True)
    vectors, y = map(np.asarray, zip(*results, strict=True))
    mean = vectors.mean(0)
    scale = np.maximum(vectors.std(0), 0.01)
    x = np.column_stack([np.clip((vectors - mean) / scale, -6, 6), np.ones(len(y))])
    weights = linear_classifier(x, y, len(LABELS), 24)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(
            file, mean=mean, scale=scale, weights=weights, labels=LABELS
        )
    tmp.replace(target)
    print("Saved", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("models/commands.npz"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    isolate()
    train(args.task, args.models, args.out, args.jobs)
