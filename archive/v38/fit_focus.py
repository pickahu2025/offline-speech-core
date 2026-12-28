from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from speechlab.offline import isolate


def build(spec, task, w, backgrounds):
    import numpy as np
    from scipy.signal import resample_poly

    from speechlab.common import SEC
    from speechlab.dataset import load_audio, read_background
    from speechlab.duplex_train import stft
    from speechlab.features import BINS, POOL, analyse
    from speechlab.focus import describe
    from speechlab.frontend import TAPS

    r, i, mode = spec
    rng = np.random.default_rng(i + 1616)
    folder = task / "data/dev/mic"
    raw = load_audio(folder / (r["id"] + ".wav"))
    start = float(r["speech_start_s"] or 0)
    end = float(r["speech_end_s"] or 0)
    silent = r["kind"] in {"echo_only", "background_only"}
    target = None
    if mode != "original":
        rate = int(rng.integers(90, 112))
        near = resample_poly(raw[:, 1:5], 100, rate, axis=0)
        near *= np.float32(10 ** (rng.uniform(-7, 4) / 20))
        shift = int(rng.integers(0, 8000))
        start = start * 100 / rate + shift / 16000
        end = end * 100 / rate + shift / 16000
        near = np.pad(near, ((shift, int(rng.integers(0, 4800))), (0, 0)))
        n = len(near)
        if mode == "crowd":
            noise = load_audio(
                folder / (backgrounds[int(rng.integers(len(backgrounds)))] + ".wav")
            )
            offset = int(rng.integers(len(noise)))
            raw = noise[(np.arange(n) + offset) % len(noise)].copy()
            power = np.mean(near**2)
            raw *= np.float32(
                np.sqrt(power / (np.mean(raw[:, 1:5] ** 2) + 1e-10))
                * 10 ** (rng.uniform(-13, 1) / 20)
            )
        elif mode == "motor":
            import soundfile as sf

            paths = sorted((task / "robot_dev/motors").glob("*.wav"))
            p = paths[int(rng.integers(len(paths)))]
            raw = load_audio(p, int(rng.integers(0, sf.info(p).frames - n)), n)
            raw *= np.float32(rng.uniform(0.5, 1.2))
        else:
            raw = read_background(task / "robot_dev", n, rng)
            if rng.random() < 0.45:
                raw[:, 1:5] *= rng.uniform(0.88, 1.12, (1, 4)).astype("f")
                raw[:, 5] *= np.float32(rng.uniform(0.8, 1.2))
        raw[:, 1:5] = np.clip(raw[:, 1:5] + near, -1, 1)
        target = near
    elif silent:
        target = np.zeros_like(raw[:, 1:5])
    elif r["condition"] == "quiet":
        target = raw[:, 1:5]
    z = stft(raw[:, 1:])
    x, s, _, _ = analyse(z, np.zeros((TAPS - 1, BINS), "F"), w)
    inputs, _ = describe(x, z, s)
    t = np.arange(len(x)) * SEC
    human = (t >= start) & (t < end + 0.025) & (not silent)
    finished = (t >= end + 0.025) & (t <= end + 0.65) & (not silent)
    weight = (t >= end - 0.20) & (t <= end + 0.25) & (not silent)
    mask = np.full((len(x), 32), -1, "f")
    if target is not None:
        a = stft(np.column_stack((target, raw[:, 5])))
        _, clean, _, _ = analyse(a, np.zeros((TAPS - 1, BINS), "F"), w)
        _, echo, _, _ = analyse(
            stft(np.column_stack((np.zeros_like(target), raw[:, 5]))),
            np.zeros((TAPS - 1, BINS), "F"),
            w,
        )
        clean -= echo
        p = abs(clean) ** 2 @ POOL
        q = abs(s - clean) ** 2 @ POOL
        mask = np.sqrt(p / (p + q + 1e-5))
    return np.column_stack((inputs, mask, human, finished, weight)).astype("f")


def train(task, models, out, jobs, epochs):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    from speechlab.common import save_json
    from speechlab.comparison import partition_id
    from speechlab.dataset import split
    from speechlab.fit_language import DEV
    from speechlab.focus import HIDDEN, INPUT
    from speechlab.offline import session
    from speechlab.router import digest
    from speechlab.splits import training_rows

    out.mkdir(parents=True, exist_ok=False)
    rows, valid = split(
        training_rows(task / "data/dev", models / "speechocean_train.txt"), 51, 0.15
    )
    if partition_id(valid) != DEV or len(rows) != 1210:
        raise ValueError("Unexpected split")
    torch.manual_seed(1616)
    torch.set_num_threads(1)
    rng = np.random.default_rng(16)
    backgrounds = [
        r["id"]
        for r in rows
        if r["condition"] == "expo" and r["kind"] == "background_only"
    ]
    specs = [(r, i, "original") for i, r in enumerate(rows)]
    for r in rows:
        if r["condition"] == "quiet" and r["kind"] in {
            "command",
            "sentence",
            "side_talk",
        }:
            for mode in ("crowd", "crowd", "motor", "echo", "echo"):
                specs.append((r, len(specs), mode))
    weights = np.load(models / "frontend.npz", allow_pickle=False)["echo"]
    examples = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, x in enumerate(
            pool.map(
                partial(build, task=task, w=weights, backgrounds=backgrounds),
                specs,
                chunksize=4,
            )
        ):
            if i % 200 == 0:
                print("features", i, len(specs), flush=True)
            examples.append(torch.from_numpy(x))
    stats = torch.cat(examples)[:, :INPUT]

    class Model(nn.Module):
        def __init__(self, stats):
            super().__init__()
            self.register_buffer("mean", stats.mean(0))
            self.register_buffer("std", stats.std(0).clamp_min(0.08))
            self.encode = nn.Sequential(
                nn.Linear(INPUT, 144), nn.SiLU(), nn.Dropout(0.12)
            )
            self.rnn = nn.GRU(144, HIDDEN, batch_first=True)
            self.out = nn.Linear(144 + HIDDEN, 34)

        def forward(self, x, h):
            z = self.encode(((x - self.mean) / self.std).clamp(-5, 5))
            y, h = self.rnn(z, h)
            return self.out(torch.cat([z, y], -1)).sigmoid(), h

    model = Model(stats)
    del stats
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    losses = []
    for epoch in range(epochs):
        order = np.argsort(
            np.asarray([len(x) for x in examples]) + rng.normal(0, 45, len(examples))
        )
        batches = [order[i : i + 48] for i in range(0, len(order), 48)]
        rng.shuffle(batches)
        batch_losses = []
        for ids in batches:
            clips = [
                examples[i][int(rng.integers(0, min(25, len(examples[i])))) :]
                for i in ids
            ]
            x = nn.utils.rnn.pad_sequence(clips, batch_first=True)
            keep = (
                torch.arange(x.shape[1])[None]
                < torch.tensor([len(t) for t in clips])[:, None]
            )
            scores, _ = model(x[:, :, :INPUT], torch.zeros(1, len(ids), HIDDEN))
            w = keep * (1 + 2 * x[:, :, -1])
            truth = x[:, :, INPUT:-3]
            mask_valid = keep & (truth[:, :, 0] >= 0)
            spec = (
                (scores[:, :, :32] - truth).square().mean(-1) * mask_valid
            ).sum() / mask_valid.sum().clamp_min(1)
            loss = (
                F.binary_cross_entropy(
                    scores[:, :, -2:], x[:, :, -3:-1], reduction="none"
                ).sum(-1)
                * w
            ).sum() / w.sum() + 6 * spec
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            batch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(batch_losses)))
        print("epoch", epoch + 1, losses[-1], flush=True)
    path = out / "focus.onnx"
    h = torch.zeros(1, 1, HIDDEN)
    torch.onnx.export(
        model.eval(),
        (torch.zeros(1, 1, INPUT), h),
        str(path),
        input_names=["x", "h"],
        output_names=["y", "hn"],
        opset_version=17,
        dynamo=False,
    )
    engine = session(path, 1)
    stream = examples[0][:, :INPUT][None]
    state = h.numpy()
    parts = []
    for frame in stream[0].numpy():
        y, state = engine.run(None, {"x": frame[None, None], "h": state})
        parts.append(y)
    np.testing.assert_allclose(
        np.concatenate(parts, axis=1), model(stream, h)[0].detach().numpy(), atol=2e-5
    )
    save_json(
        out / "training.json",
        {
            "train": len(rows),
            "examples": len(examples),
            "backgrounds": len(backgrounds),
            "dev_hash": DEV,
            "loss": losses,
            "sha256": digest(path),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    isolate()
    train(args.task, args.models, args.out, args.jobs, args.epochs)
