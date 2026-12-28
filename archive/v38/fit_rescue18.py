from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from speechlab.common import HOP, SEC, save_json
from speechlab.comparison import partition_id
from speechlab.dataset import load_audio, split
from speechlab.features import spectrum
from speechlab.offline import isolate
from speechlab.rescue18 import Detector, bank, project
from speechlab.scene import Scene
from speechlab.splits import training_rows
from qa.compare_dev import DEV, require


def prepare(spec):
    task, row, variant, seed, weights = spec
    rng = np.random.default_rng(seed)
    raw = load_audio(task / "data/dev/mic" / (row["id"] + ".wav"))
    if variant:
        path = task / "robot_dev" / f"rec_v{rng.choice([60, 100])}.wav"
        n = len(raw)
        bg = load_audio(path, int(rng.integers(0, sf.info(path).frames - n + 1)), n)
        voice = 0 if variant == 4 else 10 ** (rng.uniform(-15, 1) / 20)
        if rng.random() < 0.6:
            bg[:, 1:5] *= rng.uniform(0.87, 1.13, (1, 4))
            lag = int(rng.integers(80, 640))
            bg[lag:, 1:5] += bg[:-lag, 1:5] * rng.uniform(-0.12, 0.12, (1, 4))
        bg[:, 1:5] += raw[:, 1:5] * voice
        raw = bg.clip(-1, 1)
    z = spectrum(np.pad(raw[:, 1:], ((HOP, (-len(raw)) % HOP), (0, 0))))
    delay = np.pad(z, ((4, 0), (0, 0), (0, 0)))
    stack = np.concatenate(
        [z[:, :4], delay[3:-1, :4]]
        + [delay[4 - i : 4 - i + len(z), 4:] for i in range(5)],
        1,
    )
    x = project(stack, weights)
    t = np.arange(len(x)) * SEC - 0.08
    mask = (
        (t >= float(row["speech_start_s"] or 0))
        & (t < float(row["speech_end_s"] or 0))
        & (variant != 4)
    )
    return np.column_stack((x, mask)).astype("f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    isolate()
    train, val = split(
        training_rows(args.task / "data/dev", args.models / "speechocean_train.txt"),
        51,
        0.15,
    )
    require(partition_id(val) == DEV and len(train) == 1210, "Split mismatch")
    scene = Scene(args.models / "scene.npz", "echo")
    weights = bank(scene.echo)
    quiet = [
        r
        for r in train
        if r["condition"] == "quiet" and r["kind"] in {"command", "sentence"}
    ]
    items = [
        (args.task, row, variant, 18000 + 1400 * variant + i, weights)
        for variant in range(5)
        for i, row in enumerate(train if not variant else quiet)
    ]
    with ProcessPoolExecutor(4) as pool:
        samples = list(pool.map(prepare, items, chunksize=12))
    print("prepared", len(samples), flush=True)
    import torch
    from torch import nn

    torch.manual_seed(180)
    torch.set_num_threads(2)
    rng = np.random.default_rng(180)
    x = np.concatenate(samples)[:, :-1]
    mean = x.mean(0, dtype="d").astype("f")
    norm = (1 / x.std(0, dtype="d").clip(0.2)).astype("f")
    del x
    for s in samples:
        s[:, :-1] = (s[:, :-1] - mean) * norm

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(len(mean), 64)
            self.unit = nn.GRU(64, 48, batch_first=True)
            self.head = nn.Linear(48, 1)

        def forward(self, x):
            features = self.project(x).relu()
            return self.head(self.unit(features)[0]).squeeze(-1)

    model = Model()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004)
    logs = []
    for epoch in range(15):
        if epoch == 11:
            optim.param_groups[0]["lr"] = 0.001
        chunks = []
        for sample in samples:
            for start in range(-int(rng.integers(0, 90)), len(sample), 100):
                sub = sample[max(0, start) : start + 100]
                if len(sub) > 0:
                    chunks.append(torch.from_numpy(sub))
        rng.shuffle(chunks)
        losses = []
        for i in range(0, len(chunks), 128):
            batch = nn.utils.rnn.pad_sequence(
                chunks[i : i + 128], batch_first=True, padding_value=-1.0
            )
            y = batch[:, :, -1]
            logits = model(batch[:, :, :-1] + torch.randn_like(batch[:, :, :-1]) * 0.05)
            valid = y >= 0
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits[valid], y[valid]
            )
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
            losses.append(loss.item())
        logs.append(float(np.mean(losses)))
        print(epoch + 1, logs[-1], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.out,
        mean=mean,
        norm=norm,
        **{k: v.numpy() for k, v in model.state_dict().items()},
    )
    detector = Detector(args.out, scene.echo)
    h = np.zeros(48, "f")
    seq = samples[0][:, :-1]
    expected = model(torch.from_numpy(seq)[None]).sigmoid().detach().numpy()[0]
    values = []
    for x in seq:
        v, h = detector.predict(x / norm + mean, h)
        values.append(v)
    error = float(abs(values - expected).max())
    require(error < 1e-4, "Runtime mismatch")
    save_json(
        args.out.with_suffix(".json"),
        {
            "train": partition_id(train),
            "dev": DEV,
            "scene": scene.fingerprint,
            "detector": detector.fingerprint,
            "count": len(items),
            "losses": logs,
            "max_error": error,
        },
    )


if __name__ == "__main__":
    main()
