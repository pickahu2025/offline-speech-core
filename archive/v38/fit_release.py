from __future__ import annotations

import argparse
from pathlib import Path

from speechlab.offline import isolate


def fit(task, models, out):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    from speechlab.boundary_train import DEV, INPUT, Model, example, export
    from speechlab.common import SEC, save_json
    from speechlab.comparison import partition_id
    from speechlab.dataset import split
    from speechlab.splits import training_rows

    torch.manual_seed(151)
    torch.set_num_threads(1)
    rng = np.random.default_rng(151)
    folder = task / "data/dev"
    train, valid = split(
        training_rows(folder, models / "speechocean_train.txt"), 51, 0.15
    )
    if partition_id(valid) != DEV or len(train) != 1210:
        raise ValueError("Unexpected dev split")
    out.mkdir(parents=True, exist_ok=False)
    with np.load(models / "frontend.npz", allow_pickle=False) as data:
        weights = data["echo"]
    samples = []
    for i, r in enumerate(train):
        x = example(folder, r, weights)[:, :INPUT]
        t = (np.arange(len(x)) + 1) * SEC
        start = float(r["speech_start_s"] or 0)
        end = float(r["speech_end_s"] or 0)
        spoken = (t >= start) & (t < end + 0.04) & (end > 0)
        released = (t >= end + 0.06) & (t < end + 0.66) & (end > 0)
        focus = (t >= end - 0.18) & (t < end + 0.34) & (end > 0)
        samples.append(
            torch.from_numpy(np.column_stack((x, spoken, released, focus)).astype("f"))
        )
        if (i + 1) % 200 == 0:
            print("features", i + 1, flush=True)
    stats = torch.cat(samples)[:, :INPUT]
    model = Model(stats.mean(0), stats.std(0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    log = []
    for epoch in range(1, 15):
        model.train()
        order = np.argsort(
            np.asarray([len(x) for x in samples]) + rng.normal(0, 40, len(samples))
        )
        batches = [order[i : i + 48] for i in range(0, len(order), 48)]
        rng.shuffle(batches)
        losses = []
        for ids in batches:
            tensors = [
                samples[i][int(rng.integers(0, min(26, len(samples[i])))) :]
                for i in ids
            ]
            x = nn.utils.rnn.pad_sequence(tensors, batch_first=True)
            valid_t = (
                torch.arange(x.shape[1])[None]
                < torch.tensor([len(t) for t in tensors])[:, None]
            )
            scores, _ = model(x[:, :, :INPUT], torch.zeros(1, len(x), 64))
            spoken, released, focus = x[:, :, INPUT:].unbind(-1)
            w = valid_t * (1 + 3 * focus) * (1 + released * 1.5)
            loss = (
                F.binary_cross_entropy(
                    scores[:, :, 1], released, weight=w, reduction="sum"
                )
                + 0.5
                * F.binary_cross_entropy(
                    scores[:, :, 0], spoken, weight=w, reduction="sum"
                )
            ) / w.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            losses.append(loss.item())
        log.append({"epoch": epoch, "loss": float(np.mean(losses))})
        print(log[-1], flush=True)
        save_json(
            out / "training.json",
            {
                "training": len(train),
                "held_out": len(valid),
                "split": DEV,
                "seed": 151,
                "epochs": log,
            },
        )
    export(model, out / "release.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("runs/release"))
    args = parser.parse_args()
    isolate()
    fit(args.task, args.models, args.out)
