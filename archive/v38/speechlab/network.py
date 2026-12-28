from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import BANDS, KEYS, WIDTH


class AcousticNet(nn.Module):
    def __init__(self, hidden, mean, std):
        super().__init__()
        self.register_buffer("center", mean)
        self.register_buffer("scale", std.clamp_min(0.1))
        self.project = nn.Sequential(nn.Linear(WIDTH, hidden), nn.SiLU())
        self.memory = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, BANDS + 4 + 3 + len(KEYS))

    def forward(self, x, state=None):
        data = self.project(((x - self.center) / self.scale).clamp(-6, 6))
        output, state = self.memory(data, state)
        return self.head(output), state


def batches(data, records, size, chunk, seed=None):
    rng = np.random.default_rng(seed)
    windows = []
    for r in records:
        n = r["frames"]
        step = chunk or n
        first = -int(rng.integers(step // 2)) if seed is not None and n > step else 0
        for i in range(first, n, step):
            start = max(0, i)
            windows.append((r["start"] + start, min(n, i + step) - start))
    if seed is not None:
        rng.shuffle(windows)
    for i in range(0, len(windows), size):
        group = windows[i : i + size]
        starts, lengths = torch.as_tensor(group, device=data.device).T
        time = torch.arange(max(n for _, n in group), device=data.device)
        valid = time[None, :] < lengths[:, None]
        idx = (starts[:, None] + time).masked_fill(~valid, 0)
        yield data[idx].float(), valid


def objective(pred, batch, valid, weights):
    mask, act, lang, kw = pred.float().split([BANDS, 4, 3, len(KEYS)], -1)
    target = batch[:, :, WIDTH:-3]
    known = (target >= 0) & valid.unsqueeze(-1)
    mse = ((mask.sigmoid() - target).square() * known).sum() / known.sum().clamp_min(1)
    loss = 2 * mse
    for j, (logits, w) in enumerate(zip((act, lang, kw), weights, strict=True)):
        labels = batch[:, :, j - 3].long().masked_fill(~valid, -100)
        loss = loss + F.cross_entropy(logits.transpose(1, 2), labels, weight=w)
    return loss


def calibration(scores, truth):
    positive = truth > 0
    if not positive.any() or positive.all():
        raise ValueError("Need positive and negative validation clips")
    best = (0, 0, 1.0)
    for threshold in range(50, 1001, 5):
        hit = scores >= threshold / 1000
        fp = int((hit & ~positive).sum())
        if fp > int((~positive).sum() * 0.01):
            continue
        best = max(best, (int((hit & positive).sum()), -fp, threshold / 1000))
    tp, neg_fp, threshold = best
    return {
        "threshold": threshold,
        "hits": tp,
        "positives": int(positive.sum()),
        "false_alarms": -neg_fp,
        "negatives": int((~positive).sum()),
        "recall": tp / int(positive.sum()),
    }


@torch.no_grad()
def validate(net, data, records):
    net.eval()
    counts = np.zeros(5)
    scores = []
    total = correct = 0
    for batch, valid in batches(data, records, 32, None):
        logits = net(batch[:, :, :WIDTH])[0]
        _, act, lang, kw = logits.split([BANDS, 4, 3, len(KEYS)], -1)
        prob = act.softmax(-1)[:, :, [1, 3]].sum(-1)
        vad = (prob > 0.5) & valid
        human = (batch[:, :, -3].long() % 2 == 1) & valid
        both = (batch[:, :, -3] == 3) & valid
        counts += (
            torch.stack(
                [
                    vad.sum(),
                    human.sum(),
                    (vad & human).sum(),
                    both.sum(),
                    (both & vad).sum(),
                ]
            )
            .cpu()
            .numpy()
        )
        votes = (lang.softmax(-1)[:, :, 1:] * (prob * valid).unsqueeze(-1)).sum(
            1
        ).argmax(-1) + 1
        ref = batch[:, :, -2].masked_fill(~valid, 0).max(1).values
        total += int((ref > 0).sum())
        correct += int((votes == ref).sum())
        p = (1 - kw.softmax(-1)[:, :, 0]) * valid
        scores.extend(torch.minimum(p[:, 1:], p[:, :-1]).amax(1).tolist())
    out = calibration(
        np.array(scores), np.array([KEYS.index(r["keyword"]) for r in records])
    )
    a, b, c, d, e = counts.tolist()
    out.update(
        vad_f1=2 * c / max(a + b, 1),
        double_recall=e / max(d, 1),
        lid=correct / max(total, 1),
    )
    out["score"] = (
        0.4 * out["vad_f1"]
        + 0.25 * out["lid"]
        + 0.25 * out["recall"]
        + 0.1 * out["double_recall"]
    )
    return out
