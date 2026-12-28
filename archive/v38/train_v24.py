"""Fit an independent local keyword spotter without using development targets for calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from speechlab.dataset import split
from speechlab.offline import isolate
from speechlab.spot24 import CLASSES, WINDOW, windows
from qa.frames24 import partition
from qa.ledger20 import dump, file_hash
from qa.verify_results import require


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 32
        for width, kernel, stride in [
            (64, 5, 1),
            (80, 5, 2),
            (96, 5, 1),
            (96, 3, 2),
            (96, 3, 1),
        ]:
            layers.extend(
                (
                    nn.Conv1d(channels, width, kernel, stride, kernel // 2, bias=False),
                    nn.BatchNorm1d(width),
                    nn.SiLU(),
                )
            )
            channels = width
        self.local = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(channels * 2, len(CLASSES))
        )

    def forward(self, x):
        energy = x.amax((1, 2), keepdim=True)
        a = (x - energy).clamp(min=-12)
        z = self.local(((a - a.mean(1, keepdim=True)) * 0.36).transpose(1, 2))
        return self.head(torch.cat([z.amax(2), z.mean(2)], 1))


def dataset(folder, group, training):
    positives = []
    negatives = []
    checks = []
    for row in group:
        key = row["id"]
        label = CLASSES.index(row["keyword"]) if row["keyword"] in CLASSES else 0
        paths = (
            sorted(folder.glob(f"{key}_*.npz"))
            if training
            else [folder / f"{key}_0.npz"]
        )
        require(paths and row["split"] == "dev", "Missing development cache")
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                x = windows(data["x"])
                end = int(data["end"])
            if training:
                if label:
                    possible = [
                        (v, label) for i, v in enumerate(x, 1) if 1 <= 2 * i - end <= 15
                    ]
                    positives.extend(possible)
                else:
                    negatives.extend(x[::2])
                    if row["kind"] == "command":
                        negatives.extend(
                            v for i, v in enumerate(x, 1) if 1 <= 2 * i - end <= 15
                        )
            else:
                checks.append((x, end, label))
    if not training:
        return checks
    samples, target = zip(*positives, strict=True)
    return (
        torch.tensor(np.stack(samples)),
        torch.tensor(target),
        torch.tensor(np.stack(negatives)),
    )


def fit(data, epochs):
    pos, classes, neg = data
    print(len(pos), len(neg), flush=True)
    model = Net()
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    steps = 60
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optim, 0.003, epochs=epochs, steps_per_epoch=steps, pct_start=0.12
    )
    for epoch in range(epochs):
        model.train()
        losses = []
        for _ in range(steps):
            p = torch.randint(len(pos), (32,))
            n = torch.randint(len(neg), (96,))
            x = torch.cat((pos[p], neg[n]))
            y = torch.cat((classes[p], torch.zeros(len(n), dtype=torch.long)))
            x += torch.randn_like(x) * 0.25 + torch.randn(len(x), 1, 32) * 0.45
            f = torch.arange(32)[None, :] - torch.randint(32, (len(x), 1))
            x = torch.where(
                ((f >= 0) & (f < 3))[:, None, :], x.mean(1, keepdim=True), x
            )
            optimizer_loss = F.cross_entropy(model(x), y)
            optim.zero_grad(set_to_none=True)
            optimizer_loss.backward()
            optim.step()
            scheduler.step()
            losses.append(optimizer_loss.item())
        if (epoch + 1) % 4 == 0:
            print(epoch + 1, np.mean(losses), flush=True)
    return model.eval()


@torch.no_grad()
def calibrate(model, checks):
    positive = []
    negative = []
    for x, end, label in checks:
        y = (1 - model(torch.tensor(x.copy())).softmax(1)[:, 0]).unfold(0, 3, 1).mean(1)
        if label:
            positive.append(float(y[max(0, end // 2 - 5) : end // 2 + 12].max()))
        else:
            negative.append(float(y.max()))
    threshold = max(0.8, min(0.999999, (1 + max(negative)) / 2))
    return {
        "threshold": threshold,
        "max_negative": max(negative),
        "negatives": len(negative),
        "positives": len(positive),
        "hits": sum(x >= threshold for x in positive),
    }


def export(model, path, threshold):
    import onnx

    torch.onnx.export(
        model,
        torch.zeros(2, WINDOW, 32),
        str(path),
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"threshold": str(threshold)})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task", "cache", "out", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    isolate()
    torch.set_num_threads(3)
    torch.manual_seed(24)
    train, _ = partition(args.task)
    fitting, holdout = split(train, 24, 0.2)
    require((len(fitting), len(holdout)) == (970, 240), "Unexpected calibration split")
    model = fit(dataset(args.cache, fitting, True), 24)
    result = calibrate(model, dataset(args.cache, holdout, False))
    export(model, args.out, result["threshold"])
    result.update(fit=len(fitting), seed=24, epochs=24, sha256=file_hash(args.out))
    args.report.write_text(dump(result), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
