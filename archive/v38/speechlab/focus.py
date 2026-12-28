from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .boundary import SPATIAL, direction
from .features import BANDS, POOL, WIDTH
from .offline import session
from .router import digest

INPUT = WIDTH + SPATIAL + 3 * BANDS
HIDDEN = 112


def describe(features, spectra, residual, smooth=None):
    power = abs(residual) ** 2
    energy = np.log(power @ POOL + 1e-8)
    tonality = energy - np.log(abs(residual) @ POOL + 1e-4) * 2
    if smooth is None:
        smooth = energy[0]
    history, _ = lfilter(
        [0.04], [1.0, -0.96], energy, axis=0, zi=(0.96 * smooth)[None, :]
    )
    motion = energy - history
    x = np.concatenate(
        (features, direction(spectra), energy, tonality, motion), axis=-1
    )
    return x.astype("f"), history[-1]


class Focus:
    def __init__(self, path):
        self.engine = session(path, 1)
        self.fingerprint = digest(path)

    def stream(self):
        return FocusStream(self.engine)


class FocusStream:
    def __init__(self, engine):
        self.engine = engine
        self.hidden = np.zeros((1, 1, HIDDEN), "f")
        self.smooth = None

    def push(self, features, spectra, residual):
        x, self.smooth = describe(
            features[None], spectra[None], residual[None], self.smooth
        )
        y, self.hidden = self.engine.run(None, {"x": x[None], "h": self.hidden})
        frame = y[0, 0]
        return frame[:BANDS], float(frame[-2]), float(frame[-1])


class Tracking:
    def __init__(self, mode):
        self.mode = mode
        self.quiet = 0
        self.sustained = 0
        self.peaks = 0
        self.end_count = 0
        self.peak = 0.0

    def observe(self, prob, end):
        self.quiet = self.quiet + 1 if prob < 0.26 else 0
        self.sustained = self.sustained + 1 if prob > 0.85 else 0
        self.peak = max(prob, self.peak)
        self.peaks += int(prob > 0.8)
        self.end_count = self.end_count + 1 if prob < 0.35 and end > 0.66 else 0

    def probability(self, base, prob, active):
        if self.mode not in {"joint", "beam", "direct", "independent"}:
            return base
        if self.sustained >= 3:
            return max(base, prob)
        if active and self.quiet >= 2 and self.end_count >= 2 and self.peaks >= 5:
            return prob
        return base

    def close(self, seg, now, turn, consensus):
        if (
            self.mode == "mask"
            or not seg.active
            or now - seg.start < 0.34
            or self.peaks < 5
        ):
            return False
        elapsed = now - seg.last
        if self.mode in {"joint", "beam", "direct", "independent"}:
            return (
                self.end_count >= 3 and self.quiet >= 2 and elapsed >= 0.04 - 1e-6
            ) or (
                elapsed >= 0.12 - 1e-6
                and self.quiet >= 4
                and max(turn.quiet, consensus.silence) >= 2
            )
        return self.end_count >= 3 and elapsed >= 0.10 - 1e-6 and self.quiet >= 3

    def rescue(self, consensus, turn):
        return (
            self.mode in {"joint", "beam", "direct", "independent"}
            and self.peaks >= 7
            and self.peak > 0.96
            and turn.present >= 4
            and consensus.speech
            > (0.8 if self.mode in {"independent", "direct"} else 0.7)
        )


def protected_command(seg, consensus, probe, evidence, neural):
    if (
        neural
        or evidence.neural
        or evidence.partial
        or evidence.accepted
        or consensus.stop >= 0.33
    ):
        return True
    return any(
        item["word"] and len(seg.frames) - item["frames"] <= 8
        for item in probe.history[-2:]
    )
