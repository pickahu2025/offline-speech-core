from __future__ import annotations

from collections import deque

import numpy as np
from scipy.special import expit

from .common import HOP

WINDOW = np.hanning(HOP).astype("f")
A, B = np.triu_indices(4, 1)
HISTORY = 24


def project(frames):
    if frames.shape[-2:] != (HOP, 6):
        raise ValueError("Expected six channels and complete frames")
    x = frames[..., 1:5] * WINDOW[:, None]
    z = np.fft.rfft(x, axis=-2)[..., 4:132, :].reshape(*frames.shape[:-2], 8, 16, 4)
    power = np.square(np.abs(z)).mean(-1)
    band = np.log(power.mean(-1) + 1e-8)
    peak = np.log(power.max(-1) + 1e-8) - band
    cross = z[..., A] * z[..., B].conj()
    coherence = np.abs((cross / (np.abs(cross) + 1e-8)).mean(-2)).mean(-1)
    spatial = np.log(np.abs(z.mean(-1)).var(-1) + 1e-8) - band
    return np.concatenate([band, peak, coherence, spatial], axis=-1).astype("f")


def describe(history):
    new = history[..., -6:, :]
    prev = history[..., :-6, :]
    return np.concatenate(
        [
            new.mean(-2),
            new.std(-2),
            prev.mean(-2),
            prev.std(-2),
            new.mean(-2) - prev.mean(-2),
            history[..., -12:, :8].max(-2) - history[..., :, :8].max(-2),
        ],
        axis=-1,
    )


class Tail:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.index, self.threshold, self.left, self.right, self.value = (
                d[key] for key in ("index", "threshold", "left", "right", "value")
            )
            self.bias = d["bias"].item()
        self.trees = np.arange(len(self.index))
        self.history = deque(maxlen=HISTORY)
        self.quiet = 0
        self.playback = 0
        self.score = None

    def predict(self, x):
        node = np.zeros((*x.shape[:-1], len(self.index)), dtype=int)
        for _ in range(4):
            pair = (self.trees, node)
            feature = np.take_along_axis(x, self.index[pair], axis=-1)
            node = np.where(
                feature <= self.threshold[pair], self.left[pair], self.right[pair]
            )
        return expit(self.bias + self.value[self.trees, node].sum(-1))

    def observe(self, block):
        self.playback = (
            25 if np.abs(block[:, 5]).max() > 1 / 32768 else max(0, self.playback - 1)
        )
        self.history.append(project(block))
        self.score = None
        if len(self.history) == HISTORY and not self.playback:
            self.score = float(self.predict(describe(np.asarray(self.history))))
        self.quiet = (
            self.quiet + 1 if self.score is not None and self.score >= 0.90 else 0
        )

    def close(self, seg, now):
        return seg.active and now - seg.opened_at >= 1.65 and self.quiet >= 5
