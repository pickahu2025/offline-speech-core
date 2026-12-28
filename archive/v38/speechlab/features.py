from __future__ import annotations

import numpy as np
from scipy.fft import irfft, rfft

from .common import HOP, RATE
from .frontend import EQ, TAPS, WINDOW

BINS = HOP + 1
BANDS = 32
WIDTH = 5 * BANDS
KEYS = ("", "стоп", "стой", "хватит", "stop")
LANGS = ("none", "ru", "en")


def banks():
    centers = 700 * (np.geomspace(1, 1 + RATE / 1400, BANDS + 2) - 1)
    frequencies = np.linspace(0, RATE / 2, BINS)
    ramps = (frequencies[:, None] - centers[:-1]) / np.diff(centers)
    weights = np.maximum(0, np.minimum(ramps[:, :-1], 1 - ramps[:, 1:]))
    weights[frequencies <= centers[1], 0] = 1
    weights[frequencies >= centers[-2], -1] = 1
    return (weights / weights.sum(0)).astype("f"), weights.T.astype("f")


POOL, EXPAND = banks()


def spectrum(audio):
    frames = np.lib.stride_tricks.sliding_window_view(audio, HOP * 2, axis=0)[::HOP]
    return rfft(frames * WINDOW, axis=-1)


def analyse(spectra, history, weights):
    raw = spectra[:, :4]
    mean = raw.mean(1)
    ref = spectra[:, 4]
    history = np.concatenate((history, ref))
    pred = np.zeros_like(mean)
    for lag in range(TAPS):
        pred += history[TAPS - 1 - lag : TAPS - 1 - lag + len(ref)] * weights[:, lag]
    for i in range(3):
        pred += (raw[:, i] - raw[:, 3]) * weights[:, TAPS + i]
    active = (
        np.maximum.reduce(
            [np.max(abs(history[i : i + len(ref)]), axis=1) for i in range(TAPS)]
        )
        > 0.003
    )
    clean = mean - active[:, None] * pred
    energies = (
        abs(
            np.stack(
                [mean, clean, ref, raw[:, 0] - raw[:, 2], raw[:, 1] - raw[:, 3]], axis=1
            )
        )
        ** 2
    )
    bands = energies @ POOL
    levels = np.log(bands + 1e-8)
    features = np.concatenate(
        [
            levels[:, 1],
            levels[:, 2],
            levels[:, 0] - levels[:, 1],
            levels[:, 3] - levels[:, 0],
            levels[:, 4] - levels[:, 0],
        ],
        axis=-1,
    )
    return features, clean, bands[:, 1], history[-(TAPS - 1) :].copy()


def training_features(signal, weights, target=None):
    pad = (-len(signal)) % HOP
    padded = np.pad(signal[:, 1:], ((HOP, pad), (0, 0)))
    z = spectrum(padded)
    x, _, power, _ = analyse(z, np.zeros((TAPS - 1, BINS), "F"), weights)
    mask = np.full_like(power, -1)
    if target is not None:
        clean = spectrum(np.pad(target, (HOP, pad)))
        desired = (abs(clean) ** 2) @ POOL
        mask = np.sqrt(np.clip(desired / (power + 0.00025), 0, 1))
    return x, mask


class SpatialFilter:
    def __init__(self, weights):
        self.weights = weights
        self.prev = np.zeros((HOP, 5), "f")
        self.history = np.zeros((TAPS - 1, BINS), "F")
        self.tail = np.zeros(HOP, "f")
        self.envelope = 0.018

    def analyse(self, block):
        frames = np.vstack((self.prev, block[:, 1:]))
        self.prev = block[:, 1:].copy()
        self.spectra = spectrum(frames)
        x, s, _, self.history = analyse(self.spectra, self.history, self.weights)
        return x[0], s[0]

    def render(self, residual, mask, strength):
        gain = 1 - strength + strength * (mask @ EXPAND)
        window = irfft(residual * gain * EQ) * WINDOW
        audio = window[:HOP] + self.tail
        self.tail = window[HOP:]
        level = float(np.sqrt(audio @ audio / HOP))
        self.envelope = max(0.98 * self.envelope, level)
        return np.tanh(audio * min(12, 0.16 / max(self.envelope, 0.001))).astype("f")
