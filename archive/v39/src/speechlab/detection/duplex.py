from __future__ import annotations

import numpy as np

from speechlab.detection.boundary import SPATIAL, direction
from speechlab.frontend.features import BANDS, WIDTH
from speechlab.recognition.router import digest
from speechlab.runtime.offline import session

INPUT = WIDTH + SPATIAL + BANDS
HIDDEN = 96


def descriptor(features, spectra):
    near = features[..., :BANDS]
    ref = features[..., BANDS : 2 * BANDS]
    contrast = near - np.logaddexp(ref, np.float32(-5.8))
    return np.concatenate((features, direction(spectra), contrast), axis=-1).astype(
        "f", copy=False
    )


class Duplex:
    def __init__(self, path):
        self.engine = session(path, 1)
        self.fingerprint = digest(path)

    def stream(self):
        return DuplexStream(self.engine)


class DuplexStream:
    def __init__(self, engine):
        self.engine = engine
        self.hidden = np.zeros((1, 1, HIDDEN), "f")
        self.tail = 0

    def push(self, features, spectra):
        x = descriptor(features, spectra)[None, None]
        y, self.hidden = self.engine.run(None, {"x": x, "h": self.hidden})
        self.tail = (
            15 if features[BANDS : 2 * BANDS].max() > -5.8 else max(0, self.tail - 1)
        )
        return y[0, 0], self.tail > 0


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

    def resolve(self, text, lang, route, duration, accepted):
        from speechlab.recognition.ctc import stops, words
        from speechlab.recognition.router import KWS
        from speechlab.recognition.routing import command_text

        if accepted or stops(text):
            return text, lang
        if self.speech < 0.8 and self.address < 0.8:
            route["source"] = "duplex_noise"
            return "", "none"
        command = route.get("command")
        if (
            self.playback >= 5
            and 0.35 <= duration <= 1.65
            and self.stop >= 0.90
            and self.speech >= 0.90
            and command in KWS
            and route.get("p_command", 0) >= 0.50
            and len(words(text)) <= 1
            and text.casefold() not in {"да", "нет", "yes", "no"}
        ):
            route["source"] = "duplex_stop"
            return command_text(
                command, route.get("encoder_en", 1), route.get("acoustic_en", 1)
            )
        return text, lang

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
