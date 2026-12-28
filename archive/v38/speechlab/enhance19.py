from __future__ import annotations

import numpy as np
from scipy.special import expit, softmax

from .common import HOP
from .features import BANDS, BINS, EXPAND, POOL, spectrum
from .router import digest

TAPS = (4, 14, 8, 6)
CHANNELS = TAPS[0] * 4 + sum(TAPS[1:])
LEVELS = (0.25, 3.0, 25.0, 180.0, 1400.0, 15000.0)
HIDDEN = 96


def nonlinear(wave):
    return spectrum(np.column_stack((wave * wave * 2, wave**3 * 4)))


def matrix(z, harmonics):
    groups = (z[:, :4], z[:, 4:5], harmonics[:, :1], harmonics[:, 1:2])
    stacks = []
    for group, taps in zip(groups, TAPS, strict=True):
        history = np.pad(group, ((taps - 1, 0), (0, 0), (0, 0)))
        stacks.extend(history[i : i + len(z)] for i in reversed(range(taps)))
    return np.concatenate(stacks, axis=1)


def beams(data, weights):
    return np.einsum("...cf,fck->...kf", data, weights)


def describe(data, bank):
    raw = data[..., :4, :]
    extra = np.stack(
        (
            raw.mean(-2),
            data[..., 16, :],
            raw[..., 0, :] - raw[..., 2, :],
            data[..., 30, :],
        ),
        axis=-2,
    )
    bands = np.log((abs(np.concatenate((bank, extra), axis=-2)) ** 2) @ POOL + 1.0e-8)
    bands[..., :6, :] -= bands[..., 6:7, :]
    return bands.reshape(*bands.shape[:-2], -1)


def predict(p, x, h):
    feat = (x - p["mean"]) * p["norm"]
    hidden = np.maximum(p["projection.weight"] @ feat + p["projection.bias"], 0)
    a = p["unit.weight_ih_l0"] @ hidden + p["unit.bias_ih_l0"]
    b = p["unit.weight_hh_l0"] @ h + p["unit.bias_hh_l0"]
    r, z = expit((a[:-HIDDEN] + b[:-HIDDEN]).reshape(2, HIDDEN))
    n = np.tanh(a[-HIDDEN:] + r * b[-HIDDEN:])
    state = n + z * (h - n)
    logits = p["output.weight"] @ state + p["output.bias"]
    return softmax(logits.reshape(len(LEVELS) + 1, BANDS), axis=0), state


class Enhancer:
    def __init__(self, path, mode):
        if mode not in ("linear", "neural", "mask"):
            raise ValueError("Invalid signal enhancer")
        self.mode = mode
        self.fingerprint = digest(path)
        with np.load(path, allow_pickle=False) as f:
            self.params = dict(f)
        self.weights = self.params.pop("bank")
        if (
            self.weights.shape != (BINS, CHANNELS, len(LEVELS))
            or self.weights.dtype != np.complex64
            or not np.isfinite(self.weights).all()
            or not all(np.isfinite(v).all() for v in self.params.values())
        ):
            raise ValueError("Invalid enhancement weights")

    def stream(self):
        return Processor(self)


class Processor:
    def __init__(self, model):
        self.model = model
        self.active = False
        self.previous = np.zeros(HOP, "f")
        self.data = np.zeros((CHANNELS, BINS), "F")
        self.gain = np.ones(BANDS, "f")
        self.hidden = np.zeros(HIDDEN, "f")

    def push(self, frame, reference, original):
        harmonics = nonlinear(np.concatenate((self.previous, reference)))[0]
        self.previous = reference.copy()
        d = self.data
        d[4:16] = d[:12]
        d[:4] = frame[:4]
        d[17:30] = d[16:29]
        d[16] = frame[4]
        d[31:38] = d[30:37]
        d[30] = harmonics[0]
        d[39:44] = d[38:43]
        d[38] = harmonics[1]
        self.active = bool(np.max(abs(d[16:21])) > 0.003)
        if not self.active:
            self.gain.fill(1)
            self.hidden *= 0.9
            return original
        bank = beams(d, self.model.weights)
        if self.model.mode == "linear":
            return bank[2]
        weights, self.hidden = predict(
            self.model.params, describe(d, bank), self.hidden
        )
        estimated = np.einsum("kf,kf->f", bank, weights[:-1] @ EXPAND)
        if self.model.mode == "neural":
            return estimated
        energy = abs(original) ** 2 @ POOL
        target = abs(estimated) ** 2 @ POOL
        ratio = np.sqrt((target + 1e-7) / (energy + 1e-7))
        gain = np.clip(ratio, 0.25, 1)
        self.gain += np.where(gain > self.gain, 0.85, 0.4) * (gain - self.gain)
        return original * (self.gain @ EXPAND)
