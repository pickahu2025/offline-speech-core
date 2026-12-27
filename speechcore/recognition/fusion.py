from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from speechcore.recognition.router import KWS, digest


@dataclass(frozen=True)
class ShortVote:
    word: str
    confidence: float
    noise: float


def accepts_short(vote, original, acoustic, has_text):
    if vote.word in {"other", "noise"}:
        return False
    if vote.word in acoustic:
        return vote.confidence >= 0.42
    if vote.word in KWS:
        return vote.confidence >= 0.80
    if not has_text:
        return False
    return vote.confidence >= (0.65 if original == vote.word else 0.85)


class ShortClassifier:
    def __init__(self, path):
        self.fingerprint = digest(path)
        with np.load(path, allow_pickle=False) as data:
            self.labels = tuple(data["labels"].tolist())
            self.mean = data["mean"]
            self.scale = data["scale"]
            self.weights = data["weights"]
        if self.labels != (
            "other",
            "noise",
            "да",
            "нет",
            "yes",
            "no",
            "стой",
            "хватит",
            "stop",
        ):
            raise ValueError("Unexpected short command vocabulary")
        if (
            self.weights.shape != (3107, len(self.labels))
            or self.mean.shape != (3106,)
            or self.scale.shape != self.mean.shape
            or not (self.scale > 0).all()
        ):
            raise ValueError("Bad command classifier dimensions")

    def __call__(self, vector):
        x = np.clip((vector - self.mean) / self.scale, -6, 6)
        probabilities = softmax(x @ self.weights[:-1] + self.weights[-1])
        i = int(probabilities.argmax())
        return ShortVote(
            self.labels[i], float(probabilities[i]), float(probabilities[1])
        )


class SentenceBuffer:
    def __init__(self, sensitive=False):
        self.sensitive = sensitive
        self.count = 0
        self.confirmed_at = None
        self.primary_votes = np.zeros(2, dtype="f")
        self.primary = deque(maxlen=5)
        self.confirmed = False
        self.frames = deque(maxlen=520)
        self.votes = np.zeros(2, dtype="f")
        self.sustained = 0
        self.long = False

    def observe(self, frame, base, active, duration):
        self.frames.append(frame.audio)
        self.count += 1
        self.primary.append(base > 0.76)
        if not self.confirmed and sum(self.primary) >= 3:
            self.confirmed_at = self.count
        self.confirmed = self.confirmed or sum(self.primary) >= 3
        self.sustained = self.sustained + 1 if frame.human > 0.88 else 0
        if self.sensitive and not self.confirmed:
            self.long = self.long or (active and duration >= 1.12 - 1e-6)
            return max(base, frame.human)
        if not active:
            return max(base, frame.human) if self.sustained >= 10 else base
        self.long = self.long or duration >= 1.12 - 1e-6
        if self.long:
            return frame.human
        return base

    def select(self, audio, evidence, duration, *, detached=False):
        if (
            not self.long
            or duration < 1.12 - 1e-6
            or (evidence.accepted and not detached)
        ):
            return None
        if duration < 1.65 and (evidence.neural or evidence.partial):
            return None
        count = len(audio)
        if count > len(self.frames):
            raise RuntimeError("Misaligned sentence buffer")
        return np.concatenate(list(self.frames)[-count:])

    def trim(self, length):
        if self.confirmed_at is None:
            return 0
        desired = min(12, self.confirmed_at) + self.count - self.confirmed_at
        return max(0, length - desired)

    def reset(self):
        self.count = 0
        self.confirmed_at = None
        self.primary_votes.fill(0)
        self.primary.clear()
        self.confirmed = False
        self.frames.clear()
        self.votes.fill(0)
        self.sustained = 0
        self.long = False
