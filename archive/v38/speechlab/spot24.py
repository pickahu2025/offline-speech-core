"""Frame-level features and state for the dedicated stop detector."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .features import POOL
from .offline import session

WINDOW = 44
STEP = 2
CLASSES = ("", "стоп", "стой", "хватит", "stop")
FLOOR = 1e-8


def features(y):
    return np.log(abs(y) ** 2 @ POOL + FLOOR).astype("f")


def windows(x):
    padded = np.pad(x, ((WINDOW - 1, 0), (0, 0)), constant_values=np.log(FLOOR))
    return np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0)[
        STEP - 1 :: STEP
    ].transpose(0, 2, 1)


class Peak:
    def __init__(self, threshold):
        if not 0 < threshold < 1:
            raise ValueError("Invalid threshold")
        self.threshold = threshold
        self.until = 0
        self.last = 0
        self.recent = deque(maxlen=3)

    def push(self, frame, prob):
        if frame != self.last + STEP:
            raise ValueError("Non-contiguous scores")
        self.last = frame
        self.recent.append(prob)
        if frame < self.until or len(self.recent) < 3:
            return None
        avg = np.mean(self.recent, axis=0)
        confidence = float(1 - avg[0])
        if confidence < self.threshold:
            return None
        self.until = frame + 50
        return CLASSES[int(avg[1:].argmax()) + 1], confidence


class Spot:
    source = "cnn24"

    def __init__(self, path: Path):
        self.engine = session(path, 1)
        self.threshold = float(
            self.engine.get_modelmeta().custom_metadata_map["threshold"]
        )

    def stream(self):
        return Stream(self)

    def evaluate(self, segments):
        logits = self.engine.run(
            None, {"x": np.ascontiguousarray(segments, dtype="f")}
        )[0]
        return softmax(logits, axis=1)


class Stream:
    def __init__(self, model):
        self.model = model
        self.peak = Peak(model.threshold)
        self.ring = np.full((WINDOW, len(POOL.T)), np.log(FLOOR), "f")
        self.frame = 0

    def push(self, spectrum):
        self.ring[:-1] = self.ring[1:]
        self.ring[-1] = features(spectrum)
        self.frame += 1
        if self.frame % STEP:
            return None
        prob = self.model.evaluate(self.ring[None])[0]
        return self.peak.push(self.frame, prob)
