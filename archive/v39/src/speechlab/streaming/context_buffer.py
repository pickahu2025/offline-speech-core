from __future__ import annotations

from collections import Counter, deque

import numpy as np
from scipy.special import expit

from speechlab.core.common import HOP
from speechlab.recognition.fusion import SentenceBuffer
from speechlab.recognition.router import digest

PAST = 24
AFTER = 16
STEP = 4
BINS = (2, 6, 12, 22, 40, 70, 115, 161)
WINDOW = np.hanning(HOP).astype("f")


def descriptors(raw):
    x = raw.reshape(-1, HOP, 5)
    z = np.fft.rfft(x * WINDOW[None, :, None], axis=1)
    raw_power = (abs(z[:, :, :4]) ** 2).mean(-1)
    common = abs(z[:, :, :4].mean(-1)) ** 2
    energy = np.stack([raw_power, common, abs(z[:, :, 4]) ** 2], axis=1)
    return np.add.reduceat(energy, BINS[:-1], axis=2).astype("f")


def features(d, cut):
    if not 0 < cut <= len(d) - AFTER:
        raise ValueError("Insufficient onset history")
    prior = d[max(0, cut - PAST) : cut]
    if len(prior) < PAST:
        prior = np.pad(prior, ((PAST - len(prior), 0), (0, 0), (0, 0)), mode="reflect")
    local = np.concatenate((prior, d[cut : cut + AFTER]))
    avg = local.reshape(-1, STEP, 3, len(BINS) - 1).mean(1)
    p = np.log(avg + 1e-7)
    levels = p[:, 0]
    coherence = p[:, 1] - levels
    contrast = levels - levels.mean(0)
    return np.concatenate([levels, contrast, coherence, p[:, 2]], axis=1).ravel()


class Selector:
    def __init__(self, path, mode):
        if mode not in {"adaptive", "silence", "ambient"}:
            raise ValueError("Unknown context mode")
        self.mode = mode
        self.fingerprint = digest(path)
        with np.load(path, allow_pickle=False) as data:
            self.params = dict(data)
        self.counts = Counter()
        if not all(np.isfinite(v).all() for v in self.params.values()):
            raise ValueError("Invalid selector")
        self.score(np.zeros(280, "f"))

    def score(self, x):
        p = self.params
        z = np.clip((x - p["mean"]) / p["scale"], -5, 5)
        for i in range(2):
            z = np.maximum(z @ p[f"w{i}"] + p[f"b{i}"], 0)
        return float(expit(z @ p["w2"] + p["b2"]).item())


class ContextBuffer(SentenceBuffer):
    def __init__(self, sensitive, selector):
        super().__init__(sensitive)
        self.selector = selector
        self.frames = deque(maxlen=560)
        self.raw = deque(maxlen=PAST + AFTER)
        self.frozen = None
        self.command_prefix = 0
        self.skip_raw = 0
        self.remaining = AFTER - 12
        self.choice = None

    def capture(self, block, active):
        if not active:
            self.raw.append(block[:, 1:].copy())
        elif self.frozen is None:
            self.raw.append(block[:, 1:].copy())
            self.remaining -= 1
            if self.remaining == 0:
                self.skip_raw = (
                    max(0, len(self.raw) - (self.count + 1 - self.command_prefix))
                    if self.command_prefix
                    else 0
                )
                self.frozen = np.concatenate(self.raw)

    def select(self, audio, evidence, duration, *, detached=False):
        if self.command_prefix:
            available = self.count - self.command_prefix
            if available <= 0:
                return None
            audio = audio[-available:]
        result = super().select(audio, evidence, duration, detached=detached)
        if result is None:
            return None
        if self.choice is None:
            extra = (
                min(
                    PAST,
                    min(len(self.frames), self.count - self.command_prefix)
                    - len(audio),
                )
                if self.command_prefix
                else min(PAST, len(self.frames) - len(audio))
            )
            if extra <= 0 or self.frozen is None:
                return result
            frozen = self.frozen[self.skip_raw * HOP :]
            if (
                self.selector.mode == "ambient"
                and np.max(np.abs(frozen[:, 4])) > 1 / 32768
            ):
                return result
            data = descriptors(frozen)
            probability = self.selector.score(features(data, len(data) - AFTER))
            add = extra if probability >= 0.60 else 0
            self.choice = {
                "mode": self.selector.mode,
                "frames": add,
                "probability": probability,
            }
            self.selector.counts.update(checked=1, extended=int(add > 0), frames=add)
        add = self.choice["frames"]
        if not add:
            return result
        count = len(audio)
        if count + add > len(self.frames):
            raise RuntimeError("Insufficient retained context")
        prefix = np.concatenate(list(self.frames)[-count - add : -count])
        if self.selector.mode == "silence":
            prefix = np.zeros_like(prefix)
        return np.concatenate((prefix, result))

    def reset(self):
        super().reset()
        self.raw.clear()
        self.frozen = None
        self.command_prefix = 0
        self.skip_raw = 0
        self.remaining = AFTER - 12
        self.choice = None
