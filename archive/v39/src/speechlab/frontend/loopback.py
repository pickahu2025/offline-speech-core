from __future__ import annotations

from collections import deque
from difflib import SequenceMatcher

import numpy as np

from speechlab.core.common import RATE
from speechlab.recognition.ctc import STOP, words


def suppress_overlap(text, playback):
    near = words(text)
    far = words(playback)
    if not near or not far:
        return text

    def normalize(seq):
        return [s.replace("ё", "е") for s in seq]

    pairs = SequenceMatcher(None, normalize(near), normalize(far), autojunk=False)
    discard = set()
    for block in pairs.get_matching_blocks():
        segment = near[block.a : block.a + block.size]
        if (block.size >= 2 and sum(map(len, segment)) >= 5) or (
            block.size == 1 and len(segment[0]) >= 5
        ):
            discard.update(range(block.a, block.a + block.size))
    if not discard:
        return text
    return " ".join(s for i, s in enumerate(near) if i not in discard or s in STOP)


class ReferenceStream:
    def __init__(self, model):
        self.model = model
        self.buffer = deque(maxlen=24)
        self.stream = None
        self.voiced = 0

    def observe(self, frame, active):
        self.buffer.append(frame.copy())
        if not active or (self.stream is None and not np.any(frame)):
            return
        if self.stream is None:
            self.stream = self.model.create_stream()
        while self.buffer:
            samples = self.buffer.popleft()
            if np.max(np.abs(samples)) > 0.002:
                self.voiced += 1
            self.stream.accept_waveform(RATE, samples)
        self.advance()

    def advance(self):
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)

    def filter(self, text):
        if self.stream is None or self.voiced < 12 or len(text) < 5:
            return text
        self.stream.accept_waveform(RATE, np.zeros(6400, "f"))
        self.stream.input_finished()
        self.advance()
        return suppress_overlap(text, self.model.get_result(self.stream))
