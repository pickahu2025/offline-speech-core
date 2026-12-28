from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

import numpy as np

from speechlab.recognition.ctc import stops
from speechlab.recognition.preview import statistics


def snapshot(prefix):
    if prefix.closed:
        raise ValueError("Cannot probe a finalized stream")
    branch = copy(prefix)
    branch.blocks = list(prefix.blocks)
    while branch.index < branch.mel.num_frames_ready:
        branch._advance()
    return statistics(np.concatenate(branch.blocks))


@dataclass
class Interrupt:
    history: list[dict] = field(default_factory=list)
    next_frame: int = 24
    previous: str = ""

    def probe(self, frames, engine, duplex, *, shadow=False):
        if frames < self.next_frame or frames > 90:
            return []
        if not shadow and (duplex.stop < 0.5 or duplex.speech < 0.8):
            return []
        self.next_frame = frames + 8
        phrase, confidence, _, family, binary = engine.preview.predict(
            snapshot(engine.prefix)
        )
        tokens = stops(phrase)
        word = tokens[0] if tokens else ""
        self.history.append(
            {
                "frames": frames,
                "word": word,
                "confidence": round(confidence, 5),
                "family": round(family, 5),
                "binary": round(binary, 5),
                "stop": round(duplex.stop, 5),
                "speech": round(duplex.speech, 5),
            }
        )
        strong = word and family >= 0.90 and binary >= 0.90 and confidence >= 0.50
        confirmed = self.previous == word and duplex.stop >= 0.60
        self.previous = word if strong else ""
        return [word] if strong and confirmed and duplex.speech >= 0.8 else []
