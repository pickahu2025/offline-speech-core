"""Causal stop-word embeddings from a frozen streaming encoder."""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft

from .common import HOP
from .frontend import WINDOW

FRAMES = 38
STRIDE = 7
SAMPLES = FRAMES * HOP


def synthesize(spectra):
    parts = irfft(spectra, axis=-1) * WINDOW
    result = parts[:, :HOP].copy()
    result[1:] += parts[:-1, HOP:]
    return result.reshape(-1)


def encode(encoder, audio):
    if audio.shape != (SAMPLES,):
        raise ValueError("Expected 760 ms")
    gain = min(
        0.08 / max(1e-6, float(audio.std())),
        0.98 / max(1.0e-6, float(np.max(abs(audio)))),
    )
    stream = encoder.stream()
    stream.push(audio * gain)
    return stream.finish()


def fragment(samples, frame):
    a = samples[max(0, frame - FRAMES) * HOP : frame * HOP]
    return np.pad(a, (SAMPLES - len(a), 0)) if len(a) < SAMPLES else a


def probabilities(x, weights):
    from scipy.special import softmax

    z = np.clip((x - weights["mean"]) / weights["scale"], -5, 5)
    return softmax(z @ weights["weight"] + weights["bias"], axis=-1)


class Confirm:
    def __init__(self):
        self.prev = None
        self.unlock = 0

    def observe(self, frame, p):
        old, self.prev = self.prev, p
        if old is None or frame < self.unlock:
            return "", 0.0
        joint = np.sqrt(old[1:] * p[1:])
        from .spot24 import CLASSES

        return CLASSES[int(joint.argmax()) + 1], float(joint.sum())

    def fire(self, frame):
        self.unlock = frame + 50


class Probe:
    source = "probe24"

    def __init__(self, models):
        from .preview import PreviewEncoder
        from .router import digest

        path = models / "probe24.npz"
        self.fingerprint = digest(path)
        self.encoder = PreviewEncoder(models)
        with np.load(path, allow_pickle=False) as data:
            if str(data["encoder"]) != self.encoder.fingerprint:
                raise ValueError("Wrong speech encoder")
            self.threshold = float(data["threshold"])
            self.weights = {k: data[k] for k in ("mean", "scale", "weight", "bias")}
        if not 0 < self.threshold < 1 or (self.weights["scale"] <= 0).any():
            raise ValueError("Invalid probe calibration")
        for key, shape in (
            ("mean", (2560,)),
            ("scale", (2560,)),
            ("weight", (2560, 5)),
            ("bias", (5,)),
        ):
            a = self.weights[key]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Malformed probe")

    def stream(self):
        return Stream(self)


class Stream:
    def __init__(self, model):
        self.model = model
        self.tail = np.zeros(HOP, "f")
        self.ring = np.zeros(SAMPLES, "f")
        self.frame = 0
        self.state = Confirm()

    def push(self, spectrum):
        frame = irfft(spectrum) * WINDOW
        self.ring[:-HOP] = self.ring[HOP:]
        self.ring[-HOP:] = frame[:HOP] + self.tail
        self.tail = frame[HOP:]
        self.frame += 1
        if self.frame % STRIDE:
            return None
        vector = encode(self.model.encoder, self.ring)
        p = probabilities(vector, self.model.weights)
        word, confidence = self.state.observe(self.frame, p)
        if confidence >= self.model.threshold:
            self.state.fire(self.frame)
            return word, confidence
        return None
