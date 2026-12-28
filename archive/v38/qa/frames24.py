"""Vectorized equivalent of the causal Scene beam for offline development."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.special import softmax

from speechlab.dataset import load_audio, read_background, split
from speechlab.offline import isolate
from speechlab.scene import Scene
from speechlab.splits import training_rows
from speechlab.spot24 import CLASSES, features
from speechlab.wiener import design, transform
from qa import compare_dev as dev
from qa.ledger20 import ROOT, file_hash, read
from qa.verify_results import require


def apply(beam, stack):
    y = np.einsum("ftc,fci->tfi", stack, beam.analysis, optimize=False)
    energies = np.einsum("tfi,kfi->tkf", abs(y) ** 2, beam.precision)
    scores = beam.offset
    scores = scores - y.shape[-1] * np.log(energies + 1e-6)
    padded = np.pad(scores, ((0, 0), (0, 0), (1, 1)), mode="edge")
    w = softmax((padded[:, :, :-2] + 2 * scores + padded[:, :, 2:]) / 6, axis=1)
    gain = np.einsum("tkf,kfi->tfi", w, beam.precision)
    return np.einsum("tfi,fi,tfi->tf", y, beam.synthesis, gain)


def spectrum24(scene, x):
    spectrum = transform(x)[:-1]
    result = []
    for i in range(0, len(spectrum), 96):
        start = max(i - 4, 0)
        data = design(spectrum[start : i + 96])[:, i - start :]
        echo = np.max(abs(data[:, :, 8:]), axis=(0, 2)) > 0.003
        out = np.empty(data.shape[:2][::-1], dtype="F")
        if echo.any():
            out[echo] = apply(scene.echo, data[:, echo])
        if not echo.all():
            out[~echo] = apply(scene.motor, data[:, ~echo, :8])
        result.append(out)
    return np.concatenate(result)


def partition(task):
    dev.reference(task)
    rows = training_rows(task / "data/dev", ROOT / "models/speechocean_train.txt")
    train, valid = split(rows, 51, 0.15)
    dev.check_split({r["id"] for r in valid}, 214, dev.DEV)
    require(len(train) == 1210, "Wrong training split")
    return train, valid


def model():
    path = ROOT / "models/scene.npz"
    require(
        file_hash(path) == read(ROOT / "configs/v19.json")["scene.npz"], "Wrong filter"
    )
    return Scene(path, "both")


def process(job):
    task, key, end, seed = job
    rng = np.random.default_rng(seed)
    x = load_audio(task / "data/dev/mic" / (key + ".wav"))
    if seed:
        speed = int(rng.integers(87, 116))
        x = resample_poly(x, 100, speed, axis=0).astype("f")
        end *= 100 / speed
        if seed % 3 != 0:
            bg = read_background(task / "robot_dev", len(x), rng)
            start = int(rng.uniform(0, max(0, end - 0.42)) * 16000)
            bg[:start] = 0
            x += bg * rng.uniform(0.3, 1.3)
    y = spectrum24(_scene, x)
    return features(y), round(end * 50)


def init():
    global _scene
    _scene = model()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    isolate()
    train, valid = partition(args.task)
    args.cache.mkdir(parents=True, exist_ok=False)
    learning = {r["id"] for r in train}
    jobs = []
    for i, row in enumerate(train + valid):
        key = row["id"]
        end = float(row["speech_end_s"] or 0)
        jobs.append((args.task, key, end, 0))
        if key in learning:
            n = 5 if row["keyword"] in CLASSES[1:] else int(row["kind"] == "command")
            jobs.extend((args.task, key, end, 10000 + i * 10 + j) for j in range(n))
    with ProcessPoolExecutor(args.jobs, initializer=init) as pool:
        for i, ((_, key, _, seed), (x, end)) in enumerate(
            zip(jobs, pool.map(process, jobs, chunksize=4), strict=True)
        ):
            np.savez(args.cache / f"{key}_{seed}.npz", x=x, end=end)
            if i % 250 == 0:
                print(i, len(jobs), flush=True)
    print("ready")


if __name__ == "__main__":
    main()
