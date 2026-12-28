from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from speechlab.common import HOP, save_json
from speechlab.comparison import partition_id
from speechlab.dataset import load_audio, split
from speechlab.enhance19 import (
    CHANNELS,
    HIDDEN,
    LEVELS,
    beams,
    describe,
    matrix,
    nonlinear,
    predict,
)
from speechlab.features import BANDS, BINS, POOL, spectrum
from speechlab.offline import isolate
from speechlab.router import digest
from speechlab.splits import training_rows
from qa.compare_dev import DEV, require


def frame(raw):
    a = np.pad(raw[:, 1:], ((HOP, (-len(raw)) % HOP), (0, 0)))
    return matrix(spectrum(a), nonlinear(a[:, 4]))


def covariance(paths):
    total = np.zeros((BINS, CHANNELS, CHANNELS), "D")
    for path in paths:
        x = frame(load_audio(path)).transpose(2, 0, 1)
        for t in range(0, x.shape[1], 200):
            batch = np.ascontiguousarray(x[:, t : t + 200]).astype("D")
            total += batch.conj().transpose(0, 2, 1) @ batch
    return total / total[:, :4, :4].trace(axis1=1, axis2=2).real.mean()


def calibrate(paths, sources):
    speech = covariance(paths)
    noise = sum(covariance([p]) for p in sources) / len(sources)
    rhs = speech[:, :, :4].mean(2, keepdims=True)
    identity = np.eye(CHANNELS)
    jitter = (1.0e-5 * (speech + noise).trace(axis1=1, axis2=2).real + 1.0e-9)[
        :, None, None
    ]
    return np.concatenate(
        [
            np.linalg.solve(speech + ratio * noise + jitter * identity, rhs)
            for ratio in LEVELS
        ],
        axis=-1,
    ).astype("F")


def sample(spec):
    path, sources, number, bankpath = spec
    rng = np.random.default_rng(19000 + number)
    clean = load_audio(path)
    n = len(clean)
    source = sources[(number // 210) % 2]
    first = int(rng.integers(12 * 16000, sf.info(source).frames - n + 1))
    mix = load_audio(source, first, n)
    scale = 10 ** (rng.uniform(-13, 4) / 20)
    if rng.random() < 0.30:
        delay = int(rng.integers(130, 1000))
        mix[delay:, 1:5] += mix[:-delay, 1:5] * rng.uniform(-0.10, 0.10, (1, 4))
    if rng.random() < 0.10:
        scale = 0
    mix[:, 1:5] = np.clip(mix[:, 1:5] + scale * clean[:, 1:5], -1, 1)
    data = frame(mix)
    target = spectrum(np.pad(scale * clean[:, 1:5].mean(1), (HOP, (-n) % HOP)))
    result = beams(data, np.load(bankpath, mmap_mode="r"))
    x = describe(data, result)
    loss = abs(result - target[:, None, :]) ** 2 @ POOL
    energy = abs(target) ** 2 @ POOL
    loss = np.concatenate((loss, energy[:, None]), axis=1)
    logloss = np.log(loss + 1.0e-6)
    penalty = logloss - logloss.min(1, keepdims=True)
    importance = np.clip(((energy + loss[:, 0]) * 100) ** 0.25, 0.1, 3.0)
    return np.column_stack((x, penalty.reshape(len(x), -1), importance)).astype("f")


def train(samples):
    import torch
    from torch import nn

    torch.manual_seed(190)
    torch.set_num_threads(3)
    rng = np.random.default_rng(190)
    width = 10 * BANDS
    x = np.concatenate([s[:, :width] for s in samples])
    mean = x.mean(0, dtype="d").astype("f")
    norm = (1 / x.std(0, dtype="d").clip(0.2)).astype("f")
    del x
    for s in samples:
        s[:, :width] = (s[:, :width] - mean) * norm

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(width, 128)
            self.unit = nn.GRU(128, HIDDEN, batch_first=True)
            self.output = nn.Linear(HIDDEN, (len(LEVELS) + 1) * BANDS)

        def forward(self, x):
            features = self.projection(x).relu()
            y = self.unit(features)[0]
            return self.output(y).reshape(*x.shape[:2], -1, BANDS)

    model = Model()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004)
    logs = []
    for epoch in range(14):
        if epoch == 10:
            optim.param_groups[0]["lr"] = 0.001
        chunks = []
        for s in samples:
            for start in range(-int(rng.integers(0, 76)), len(s), 80):
                sub = s[max(0, start) : start + 80]
                if len(sub):
                    chunks.append(torch.from_numpy(sub))
        rng.shuffle(chunks)
        losses = []
        for i in range(0, len(chunks), 96):
            batch = nn.utils.rnn.pad_sequence(chunks[i : i + 96], batch_first=True)
            x = batch[:, :, :width]
            logits = model(x + torch.randn_like(x) * 0.04)
            penalty = batch[:, :, width:-BANDS].reshape_as(logits)
            weights = batch[:, :, -BANDS:]
            labels = (-penalty * 1.6).softmax(-2)
            loss = (
                -(labels * logits.log_softmax(-2)).sum(-2) * weights
            ).sum() / weights.sum()
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
            losses.append(loss.item())
        logs.append(float(np.mean(losses)))
        print(epoch + 1, logs[-1], flush=True)
    params = {
        "mean": mean,
        "norm": norm,
        **{k: v.numpy() for k, v in model.state_dict().items()},
    }
    probe = samples[0][:, :width]
    expected = model(torch.from_numpy(probe)[None]).softmax(-2).detach().numpy()[0]
    h = np.zeros(HIDDEN, "f")
    values = []
    for x in probe:
        v, h = predict(params, x / norm + mean, h)
        values.append(v)
    error = float(abs(values - expected).max())
    require(error < 1.0e-4, "GRU export mismatch")
    return params, logs, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    isolate()
    data = args.task / "data/dev"
    trainset, val = split(
        training_rows(data, args.models / "speechocean_train.txt"), 51, 0.15
    )
    require(partition_id(val) == DEV and len(trainset) == 1210, "Split mismatch")
    quiet = sorted(
        [
            data / "mic" / (r["id"] + ".wav")
            for r in trainset
            if r["condition"] == "quiet" and r["kind"] in {"command", "sentence"}
        ]
    )
    sources = [args.task / "robot_dev" / f"rec_v{v}.wav" for v in (60, 100)]
    require(len(quiet) == 210, "Unexpected training data")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=args.out.parent) as tmp:
        bank = calibrate(quiet, sources)
        path = Path(tmp) / "filters.npy"
        np.save(path, bank)
        print("calibrated", bank.shape, flush=True)
        items = [(p, sources, i, path) for i, p in enumerate(quiet * 4)]
        with ProcessPoolExecutor(4) as pool:
            samples = list(pool.map(sample, items, chunksize=6))
        print("prepared", len(samples), flush=True)
    params, logs, error = train(samples)
    np.savez_compressed(args.out, bank=bank, **params)
    save_json(
        args.out.with_suffix(".json"),
        {
            "train": partition_id(trainset),
            "dev": DEV,
            "sources": [digest(p) for p in sources],
            "quiet": len(quiet),
            "mixtures": len(samples),
            "losses": logs,
            "max_error": error,
            "sha256": digest(args.out),
        },
    )


if __name__ == "__main__":
    main()
