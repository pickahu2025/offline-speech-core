import numpy as np

from .boundary import direction
from .features import BANDS


def descriptor(features, spectra):
    near = features[..., :BANDS]
    ref = features[..., BANDS : 2 * BANDS]
    contrast = near - np.logaddexp(ref, np.float32(-5.8))
    return np.concatenate((features, direction(spectra), contrast), axis=-1).astype(
        "f", copy=False
    )


def combine(base, other, scores, active, mode):
    if mode == "mask" or not active:
        return base, other
    human = float(scores[BANDS])
    if mode == "focus":
        return 0.25 * base + 0.75 * human, 0.25 * other + 0.75 * human
    return 0.55 * base + 0.45 * human, 0.55 * other + 0.45 * human


class Consensus:
    def __init__(self):
        from collections import deque

        self.window = deque(maxlen=6)
        self.speech = self.stop = self.address = 0.0
        self.playback = 0
        self.silence = 0

    def observe(self, scores, active):
        self.window.append(scores[BANDS:].copy())
        self.playback += int(active)
        self.silence = self.silence + 1 if scores[BANDS] < 0.18 else 0
        if len(self.window) == self.window.maxlen:
            speech, address, stop = sum(self.window) / len(self.window)
            self.speech = max(self.speech, float(speech))
            self.address = max(self.address, float(address))
            self.stop = max(self.stop, float(stop))

    def complete(self, seg, now, boundary):
        if not seg.active:
            return False
        if seg.complete(now):
            return True
        return (
            boundary.present >= 5
            and boundary.quiet >= 4
            and self.silence >= 4
            and now - seg.last >= 0.18 - 1e-6
            and now - seg.start < 1.12
        )
