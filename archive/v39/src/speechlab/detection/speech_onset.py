from __future__ import annotations

from collections import deque

import numpy as np

from speechlab.detection.activity import Activity
from speechlab.recognition.ctc import STOP, words


def reserved(text):
    return any(
        token.strip("'") in (STOP | {"speechlab", "спичлабс", "спичлаб"})
        for token in words(text)
    )


class StreamingVoice:
    def __init__(self, engine):
        self.engine = engine
        self.state = np.zeros((2, 1, 128), dtype="f")
        self.tail = np.zeros(64, dtype="f")
        self.rate = np.array(16000, dtype=np.int64)
        self.recent = deque(maxlen=6)

    def push(self, signal):
        self.tail = np.concatenate((self.tail, signal))
        while self.tail.size >= 576:
            y, self.state = self.engine.run(
                None,
                {"input": self.tail[:576][None], "state": self.state, "sr": self.rate},
            )
            self.recent.append(float(y[0, 0]))
            self.tail = self.tail[512:]
        return sum(x >= 0.5 for x in self.recent) >= 2


class Opening(Activity):
    def __init__(self, detector, engine):
        super().__init__(detector)
        self.voice = StreamingVoice(engine) if engine is not None else None
        self.mute = 0

    def reset_turn(self):
        super().reset_turn()
        self.lifted = 0
        self.spatial_only = 0
        self.blocked = 0

    def step(self, block, spectra, probability, segment):
        active = segment.active
        playback = np.max(np.abs(block[:, 5])) > 1 / 32768
        if playback and not active and not self.mute:
            segment.evidence.clear()
            segment.evidence.extend(self.natural)
        super().observe(spectra, probability, active, False)
        if playback:
            if self.voice and self.mute != 20:
                self.voice = StreamingVoice(self.voice.engine)
            self.mute = 20
            return probability
        elif self.mute:
            self.mute -= 1
        confirmed = self.voice is None or self.voice.push(block[:, 1:5].mean(axis=1))
        value = self.history[-1]
        if self.mute or self.regular:
            return probability
        if not active and value > 0.93 and self.voiced >= 3:
            self.spatial_only += 1
            if not confirmed:
                self.blocked += 1
                return probability
        elif not (active and self.opened and value > 0.8):
            return probability
        if probability <= 0.76:
            self.lifted += 1
        return max(probability, value)

    def trace(self):
        return {
            **super().trace(),
            "lifted": self.lifted,
            "proposed": self.spatial_only,
            "blocked": self.blocked,
        }
