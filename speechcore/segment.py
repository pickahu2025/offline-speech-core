from collections import deque

import numpy as np

from .common import SEC


class Segmenter:
    def __init__(self, endpoint_ms=280):
        self.pause = endpoint_ms / 1000
        self.history = deque(maxlen=12)
        self.frames = []
        self.evidence = deque(maxlen=5)
        self.start = self.last = self.opened_at = 0.0
        self.active = False

    def feed(self, audio, prob, now):
        self.history.append(audio)
        self.evidence.append(prob > 0.76)
        if not self.active:
            if sum(self.evidence) < 3:
                return None
            self.start = max(0, now - (len(self.evidence) + 1) * SEC)
            self.active = True
            self.opened_at = now
            self.frames = list(self.history)
            new = np.concatenate(self.frames)
            self.last = now
        else:
            self.frames.append(audio)
            new = audio
        if prob > 0.64:
            self.last = now
        return new

    def complete(self, now):
        return self.active and (
            now - self.last >= self.pause - 1e-6 or now - self.start >= 10.0
        )
