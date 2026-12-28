from __future__ import annotations

import numpy as np
from scipy.special import expit

from speechlab.frontend.features import BINS, POOL
from speechlab.recognition.router import digest


def bank(beam):
    return np.einsum(
        "fci,kfi,fi->cfk",
        beam.analysis,
        beam.precision[[1, 3, 4]],
        beam.synthesis,
        optimize=True,
    ).astype("F")


def project(stacked, weights):
    output = np.einsum("...cf,cfk->...kf", stacked, weights)
    raw = stacked[..., :4, :]
    power = np.concatenate(
        (
            abs(output) ** 2,
            (abs(raw) ** 2).mean(axis=-2, keepdims=True),
            abs(stacked[..., 8:9, :]) ** 2,
            abs(raw[..., :1, :] - raw[..., 3:4, :]) ** 2,
        ),
        axis=-2,
    )
    bands = np.log(power @ POOL + 1.0e-7)
    bands[..., [0, 2, 4, 5], :] -= bands[..., 3:4, :]
    return bands.reshape(*bands.shape[:-2], -1)


class Detector:
    def __init__(self, path, beam):
        self.fingerprint = digest(path)
        self.bank = bank(beam)
        with np.load(path, allow_pickle=False) as data:
            self.params = dict(data)
        if not all(np.isfinite(v).all() for v in self.params.values()):
            raise ValueError("Invalid spatial detector weights")

    def predict(self, features, state):
        p = self.params
        value = (features - p["mean"]) * p["norm"]
        hidden = np.maximum(0, p["project.weight"] @ value + p["project.bias"])
        x = p["unit.weight_ih_l0"] @ hidden + p["unit.bias_ih_l0"]
        h = p["unit.weight_hh_l0"] @ state + p["unit.bias_hh_l0"]
        r, z = expit((x[: -len(state)] + h[: -len(state)]).reshape(2, -1))
        n = np.tanh(x[-len(state) :] + r * h[-len(state) :])
        state = (state - n) * z + n
        prob = expit(p["head.weight"] @ state + p["head.bias"])
        return float(prob[0]), state


class Activity:
    def __init__(self, detector):
        from collections import deque

        self.detector = detector
        self.hidden = np.zeros(48, "f")
        self.frames = np.zeros((13, BINS), "F")
        self.history = deque(maxlen=12)
        self.natural = deque(maxlen=5)
        self.reset_turn()

    def reset_turn(self):
        self.history.clear()
        self.natural.clear()
        self.opened = False
        self.regular = False
        self.peak = 0.0
        self.voiced = 0

    def observe(self, frame, probability, active, extend):
        x = self.frames
        x[9:] = x[8:-1]
        x[8] = frame[4]
        x[4:8] = x[:4]
        x[:4] = frame[:4]
        value, self.hidden = self.detector.predict(
            project(x, self.detector.bank), self.hidden
        )
        self.history.append(value)
        self.natural.append(probability > 0.76)
        self.regular |= sum(self.natural) >= 3
        if not active:
            self.peak = max(self.history)
            self.voiced = sum(v > 0.8 for v in self.history)
        else:
            self.peak = max(self.peak, value)
            self.voiced += int(value > 0.8)
        if extend and not active and value > 0.93 and self.voiced >= 3:
            return max(probability, value)
        if self.opened and not self.regular and value > 0.8:
            return max(probability, value)
        return probability

    def can_extend_duplex(self):
        return not self.opened or self.regular

    def admit(self):
        return self.peak >= 0.95 and self.voiced >= 4

    def trace(self):
        return {
            "peak": round(self.peak, 5),
            "voiced": self.voiced,
            "opened": self.opened,
            "regular": self.regular,
        }
