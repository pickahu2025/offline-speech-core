import hashlib
import json
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from speechlab.frontend.features import BANDS, BINS, KEYS, SpatialFilter
from speechlab.runtime.offline import session


@dataclass
class Frame:
    audio: np.ndarray
    human: float
    votes: np.ndarray
    keyword: str


class Detector:
    def __init__(self, models, weights, quantized=False):
        meta = json.loads((models / "acoustic.json").read_text())
        path = models / ("acoustic.int8.onnx" if quantized else "acoustic.onnx")
        if (
            hashlib.sha256(path.read_bytes()).hexdigest() != meta["hashes"][path.name]
            or hashlib.sha256(weights.tobytes()).hexdigest() != meta["echo"]
        ):
            raise ValueError("Mismatched acoustic model")
        self.engine = session(path, 1)
        self.hidden = meta["hidden"]
        self.threshold = meta["metrics"]["threshold"]
        self.weights = weights
        self.fingerprint = meta["hashes"][path.name]
        self.data = meta["data"]

    def stream(self, adaptive=False):
        return Stream(self, adaptive)


class Stream:
    def __init__(self, model, adaptive):
        self.model = model
        self.memory = np.zeros((1, 1, model.hidden), "f")
        self.front = SpatialFilter(model.weights)
        self.previous = 0.0
        self.previous_word = ""
        self.adaptive = adaptive
        self.correction = np.zeros(BINS, "F")
        self.power = np.zeros(BINS, "f")

    def cancel(self, residual, robot):
        ref = self.front.history[-1]
        self.power = 0.85 * self.power + 0.15 * abs(ref) ** 2
        residual = residual - ref * self.correction
        if robot > 0.85:
            self.correction += (
                0.025 * ref.conj() * residual / (self.power + abs(ref) ** 2 + 0.001)
            )
            self.correction /= np.maximum(1, abs(self.correction) / 0.35)
        return residual

    def push(self, block):
        features, residual = self.front.analyse(block)
        return self.advance(features, residual)

    def advance(self, features, residual, enhancement=None):
        logits, self.memory = self.model.engine.run(
            None, {"features": features[None, None], "memory": self.memory}
        )
        z = logits[0, 0]
        activity = softmax(z[BANDS : BANDS + 4])
        human = float(activity[1] + activity[3])
        votes = softmax(z[BANDS + 4 : BANDS + 7])[1:] * human
        kw = softmax(z[BANDS + 7 :])
        score = float(1 - kw[0])
        from speechlab.detection.evidence import key

        candidate = KEYS[1 + kw[1:].argmax()]
        event = (
            candidate
            if min(self.previous, score) >= self.model.threshold
            and self.previous_word == key(candidate)
            else ""
        )
        self.previous_word = key(candidate)
        self.previous = score
        if self.adaptive:
            residual = self.cancel(residual, activity[2])
        mask = expit(z[:BANDS])
        if enhancement is not None:
            mask = 0.25 * mask + 0.75 * enhancement
        audio = self.front.render(
            residual, mask, 0.95 if enhancement is not None else 0.8
        )
        return Frame(audio, human, votes, event)
