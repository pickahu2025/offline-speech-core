from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .common import SEC
from .dataset import split
from .evidence import key
from .frontend import blocks
from .recognition import RussianCTC
from .router import GRAPH, LABELS, summarize
from .runtime import Detector
from .splits import training_rows


def init_worker(models, folder):
    global detector, encoder, source
    source = folder
    detector = Detector(
        models, np.load(models / "frontend.npz", allow_pickle=False)["echo"]
    )
    encoder = RussianCTC(models / GRAPH, threads=1)


def embed(row):
    stream = detector.stream()
    speech = row["lang"] in ("ru", "en")
    start = max(0, int(float(row["speech_start_s"] or 0) / SEC) - 14) if speech else 0
    end = int(float(row["speech_end_s"] or 0) / SEC) + 17 if speech else 80
    frames = []
    for i, (block, _) in enumerate(blocks(source / (row["id"] + ".wav"))):
        if i >= end:
            break
        part = stream.push(block)
        if i >= start:
            frames.append(part.audio)
    vector = summarize(encoder.infer(np.concatenate(frames)))
    word = key(row["keyword"])
    return (
        vector,
        {"ru": 0, "en": 1}.get(row["lang"], -1),
        LABELS.index(word) if word in LABELS else 0,
    )


def extract(task, models, jobs):
    folder = task / "data/dev"
    rows = training_rows(folder, models / "speechocean_train.txt")
    detector = Detector(
        models, np.load(models / "frontend.npz", allow_pickle=False)["echo"]
    )
    cfg = detector.data
    train, valid = split(rows, cfg["seed"], cfg["validation"])
    samples = []
    del detector
    with ProcessPoolExecutor(
        jobs, initializer=init_worker, initargs=(models, folder / "mic")
    ) as pool:
        for i, result in enumerate(pool.map(embed, train, chunksize=4), 1):
            samples.append(result)
            if i % 50 == 0:
                print(i, len(train), flush=True)
    print("train", len(train), "held out", len(valid), flush=True)
    return tuple(np.asarray(v) for v in zip(*samples, strict=True))


def linear_classifier(x, y, n_classes, regularization, *, ftol=1e-8, maxiter=500):
    selected = y >= 0
    x = x[selected].astype(np.float64)
    y = y[selected]
    counts = np.bincount(y, minlength=n_classes)
    if min(counts) == 0:
        raise ValueError("Missing class in training split")
    weights = (len(y) / (n_classes * counts[y])) ** 0.5
    target = np.eye(n_classes)[y]

    def loss(w):
        matrix = w.reshape(-1, n_classes)
        log_p = log_softmax(x @ matrix, axis=1)
        objective = -(
            log_p * target * weights[:, None]
        ).sum() + regularization * 0.5 * np.sum(matrix[:-1] ** 2)
        gradient = x.T @ ((np.exp(log_p) - target) * weights[:, None])
        gradient[:-1] += regularization * matrix[:-1]
        return objective, gradient.ravel()

    optimum = minimize(
        loss,
        np.zeros(x.shape[1] * n_classes),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": ftol},
    )
    if not optimum.success:
        raise RuntimeError(optimum.message)
    return optimum.x.reshape(-1, n_classes).astype("f")


def fit(data, path):
    vectors, languages, commands = data
    mean = vectors.mean(0)
    scale = np.maximum(vectors.std(0), 0.01)
    x = np.column_stack(
        [np.clip((vectors - mean) / scale, -6, 6), np.ones(len(vectors))]
    )
    lid = linear_classifier(x, languages, 2, 12)
    command = linear_classifier(x, commands, len(LABELS), 8)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(
            f, mean=mean, scale=scale, lid=lid, command=command, labels=LABELS
        )
    temp.replace(path)
