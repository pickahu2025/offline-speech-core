from __future__ import annotations

import numpy as np

from speechlab.frontend.features import WIDTH
from speechlab.recognition.router import digest
from speechlab.runtime.offline import session

SPATIAL = 36
PAIRS = np.triu_indices(4, 1)


def direction(spectrum):
    z = spectrum[..., :4, 8:152]
    normalized = z / np.maximum(abs(z), 1e-5)
    a, b = PAIRS
    cross = normalized[..., a, :] * normalized[..., b, :].conj()
    bands = cross.reshape(*cross.shape[:-1], 3, 48).mean(-1)
    return np.concatenate([bands.real, bands.imag], axis=-1).reshape(
        *z.shape[:-2], SPATIAL
    )


class Boundary:
    def __init__(self, path):
        self.fingerprint = digest(path)
        self.model = session(path, 1)

    def stream(self):
        return BoundaryStream(self.model)


class BoundaryStream:
    def __init__(self, model):
        self.model = model
        self.hidden = np.zeros((1, 1, 64), "f")

    def push(self, features, spectrum):
        x = np.concatenate((features, direction(spectrum)))
        scores, self.hidden = self.model.run(
            None, {"x": x.reshape(1, 1, WIDTH + SPATIAL), "h": self.hidden}
        )
        return tuple(float(x) for x in scores[0, 0])


class TurnState:
    def __init__(self):
        self.mass = 0.0
        self.total = 0.0
        self.quiet = 0
        self.present = 0

    def update(self, speech, addressed):
        self.quiet = self.quiet + 1 if speech < 0.25 else 0
        self.present += int(speech >= 0.7)
        self.total += speech * addressed
        self.mass += speech

    def score(self):
        return self.total / max(1.0, self.mass)

    def complete(self, seg, now, mode):
        if not seg.active:
            return False
        if mode == "fixed" or self.present < 4:
            return seg.complete(now)
        duration = now - seg.start
        silence = now - seg.last
        if duration >= 10.0 or silence >= max(0.42, seg.pause) - 1e-6:
            return True
        if seg.complete(now):
            return self.quiet >= 2 or duration < 1.12
        if mode == "brief" and duration >= 1.12:
            return False
        return self.quiet >= 4 and silence >= 0.14 - 1e-6


def endpoint(seg, now, turn, mode, duplex=None, swift=False):
    if not seg.active:
        return ""
    if now - seg.start >= 10:
        return "limit"
    if turn is None:
        return "pause" if seg.complete(now) else ""
    if mode in {"brief", "adaptive"}:
        return mode if turn.complete(seg, now, mode) else ""
    if seg.complete(now):
        return "pause"
    if duplex is None:
        return ""
    if duplex.complete(seg, now, turn):
        return "short"
    if swift or mode == "joint":
        if (
            turn.present >= 4
            and turn.quiet >= 3
            and duplex.silence >= 3
            and now - seg.last >= 0.16 - 1e-6
        ):
            return "agreement"
    return ""
