from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .boundary import SPATIAL, direction
from .common import HOP, SEC, save_json
from .comparison import partition_id
from .dataset import load_audio, split
from .features import BINS, WIDTH, analyse, spectrum
from .frontend import TAPS
from .offline import session
from .splits import training_rows

DEV = "a0bbbca6cb05347e2dda59578f69f0699b61fe14c03be029f0d5ff0db2037834"
INPUT = WIDTH + SPATIAL


def example(folder, row, weights):
    audio = load_audio(folder / "mic" / (row["id"] + ".wav"))
    padded = np.pad(audio[:, 1:], ((HOP, (-len(audio)) % HOP), (0, 0)))
    z = spectrum(padded)
    x = analyse(z, np.zeros((TAPS - 1, BINS), "F"), weights)[0]
    t = (np.arange(len(x)) + 1) * SEC - 0.10
    a = float(row["speech_start_s"] or 0)
    b = float(row["speech_end_s"] or 0)
    active = (t >= a) & (t < b)
    focus = 1.0 + 3.0 * ((t > b - 0.25) & (t < b + 0.35) & (b > 0))
    target = np.full(len(x), float(row["addressed"] == "yes"))
    return np.column_stack((x, direction(z), active, focus, target)).astype("f")


class Model(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale.clamp_min(0.02))
        self.project = nn.Sequential(nn.Linear(INPUT, 64), nn.SiLU(), nn.Dropout(0.12))
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 2)

    def forward(self, x, h):
        x = self.project(((x - self.mean) / self.scale).clamp(-6, 6))
        seq, h = self.gru(x, h)
        return self.head(seq).sigmoid(), h


def batch_loss(net, batch, lengths):
    scores, _ = net(batch[:, :, :INPUT], torch.zeros(1, len(batch), 64))
    active, focus, target = batch[:, :, INPUT:].unbind(-1)
    mask = torch.arange(batch.shape[1])[None] < lengths[:, None]
    w = mask * focus * (1 + active)
    speech = (
        F.binary_cross_entropy(scores[:, :, 0], active, weight=w, reduction="sum")
        / w.sum()
    )
    aw = active * (1 + 2 * (1 - target))
    address = F.binary_cross_entropy(
        scores[:, :, 1], target, weight=aw, reduction="sum"
    ) / aw.sum().clamp_min(1)
    return speech + 0.35 * address


def export(net, path):
    net.eval()
    h = torch.zeros(1, 1, 64)
    x = torch.zeros(1, 1, INPUT)
    torch.onnx.export(
        net,
        (x, h),
        str(path),
        input_names=["x", "h"],
        output_names=["scores", "next"],
        opset_version=17,
        dynamo=False,
    )
    m = session(path, 1)
    probe = torch.randn((1, 100, INPUT)) * net.scale + net.mean
    with torch.inference_mode():
        expected = net(probe, h)[0].numpy()
    state = h.numpy()
    parts = []
    for frame in probe.numpy()[0]:
        y, state = m.run(None, {"x": frame[None, None], "h": state})
        parts.append(y)
    np.testing.assert_allclose(np.concatenate(parts, axis=1), expected, atol=1e-5)


def fit(task, models, out):
    torch.manual_seed(51)
    torch.set_num_threads(1)
    rng = np.random.default_rng(51)
    folder = task / "data/dev"
    train, valid = split(
        training_rows(folder, models / "speechocean_train.txt"), 51, 0.15
    )
    if partition_id(valid) != DEV or len(train) != 1210:
        raise ValueError("Unexpected development split")
    out.mkdir(parents=True, exist_ok=False)
    with np.load(models / "frontend.npz", allow_pickle=False) as data:
        weights = data["echo"]
    examples = []
    for i, r in enumerate(train):
        examples.append(torch.from_numpy(example(folder, r, weights)))
        if (i + 1) % 200 == 0:
            print("features", i + 1, flush=True)
    stats = torch.cat(examples)[:, :INPUT]
    model = Model(stats.mean(0), stats.std(0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    log = []
    for epoch in range(1, 13):
        model.train()
        order = np.argsort(
            np.asarray([len(x) for x in examples]) + rng.normal(0, 40, len(examples))
        )
        batches = [order[i : i + 48] for i in range(0, len(order), 48)]
        rng.shuffle(batches)
        losses = []
        for ids in batches:
            tensors = [
                examples[i][int(rng.integers(0, min(26, len(examples[i])))) :]
                for i in ids
            ]
            x = nn.utils.rnn.pad_sequence(tensors, batch_first=True)
            loss = batch_loss(model, x, torch.tensor([len(t) for t in tensors]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            losses.append(loss.item())
        log.append({"epoch": epoch, "loss": float(np.mean(losses))})
        print(log[-1], flush=True)
        if epoch in (6, 12):
            export(model, out / f"boundary_{epoch:02}.onnx")
        save_json(
            out / "training.json",
            {
                "training": len(train),
                "held_out": len(valid),
                "split": DEV,
                "epochs": log,
            },
        )
