"""Causal auxiliary end decision. The baseline may still close at any time."""

from collections import deque
from math import isfinite


class EndGate:
    def __init__(self, model):
        self.stream = model.stream()
        self.threshold = float(model.threshold)
        if not isfinite(self.threshold) or not 0 < self.threshold <= 1:
            raise ValueError("Invalid end threshold")
        self.scores = deque(maxlen=3)

    def push(self, residual):
        score = float(self.stream.push(residual))
        if not 0 <= score <= 1:
            raise ValueError("Invalid end probability")
        self.scores.append(score)

    def decision(self, seg, now, turn, consensus, confirmed):
        if not seg.active:
            self.scores.clear()
            return None
        if (
            not confirmed
            or now - seg.start < 0.44 - 1e-6
            or len(self.scores) != 3
            or min(self.scores) < self.threshold
        ):
            return None
        if now - seg.last < 0.04 - 1e-6 and min(turn.quiet, consensus.silence) < 2:
            return None
        return {
            "scores": list(self.scores),
            "threshold": self.threshold,
            "quiet": turn.quiet,
            "silence": consensus.silence,
            "confirmed": bool(confirmed),
            "duration_s": now - seg.start,
        }
