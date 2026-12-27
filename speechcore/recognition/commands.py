from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from speechcore.recognition.ctc import stops, words
from speechcore.recognition.router import digest, summarize


def describe(outputs):
    _, mid, late = outputs
    n = len(mid[0])
    factors = np.linspace(1, -1, n, dtype="f")
    return np.concatenate(
        (
            summarize(outputs),
            (factors[:, None] * mid[0]).mean(0),
            (factors[:, None] * late[0]).mean(0),
        )
    )


@dataclass(frozen=True)
class Intent:
    phrase: str
    confidence: float

    def accept(self, text, acoustic):
        if self.phrase == "other" or not words(text) or len(words(text)) > 2:
            return False
        old = stops(text)
        new = stops(self.phrase)
        if old:
            tokens = words(text)
            if len(tokens) > 1 and len(tokens[0]) >= 3:
                return False
            return new == old and self.confidence >= 0.55
        if new:
            return self.confidence >= 0.93 or (
                new[0] in acoustic and self.confidence >= 0.65
            )
        return self.confidence >= 0.7 and self.phrase.isascii() == text.isascii()


class IntentHead:
    def __init__(self, path):
        self.fingerprint = digest(path)
        with np.load(path, allow_pickle=False) as f:
            self.labels = tuple(f["labels"].tolist())
            if (
                not self.labels
                or self.labels[0] != "other"
                or any(not s or s != " ".join(words(s)) for s in self.labels)
            ):
                raise ValueError("Invalid intent vocabulary")
            for k, shape in [
                ("mean", (4642,)),
                ("scale", (4642,)),
                ("weights", (4643, len(self.labels))),
            ]:
                value = f[k]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid intent parameter {k}")
                setattr(self, k, value)
            if not (self.scale > 0).all():
                raise ValueError("Invalid intent scale")

    def __call__(self, outputs):
        x = np.clip((describe(outputs) - self.mean) / self.scale, -6, 6)
        p = softmax(x @ self.weights[:-1] + self.weights[-1])
        i = int(p.argmax())
        return Intent(self.labels[i], float(p[i]))
