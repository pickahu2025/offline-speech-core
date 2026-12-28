from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

import numpy as np

from .preview import statistics
from .recognition import stops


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


@dataclass
class Pulse(Interrupt):
    next_frame: int = 20
    require_consensus: bool = False

    def probe(self, frames, engine, duplex, *, shadow=False):
        if frames < self.next_frame or frames > 90:
            return []
        if not shadow and (duplex.stop < 0.33 or duplex.speech < 0.73):
            return []
        self.next_frame = frames + 4
        phrase, confidence, _, family, binary = engine.preview.predict(
            snapshot(engine.prefix)
        )
        tokens = stops(phrase)
        word = tokens[0] if tokens else ""
        return self.decide(
            frames, word, confidence, family, binary, duplex.stop, duplex.speech
        )

    def decide(self, frames, word, confidence, family, binary, stop, speech):
        from .evidence import key

        values = {
            "frames": frames,
            "word": word,
            "confidence": round(confidence, 5),
            "family": round(family, 5),
            "binary": round(binary, 5),
            "stop": round(stop, 5),
            "speech": round(speech, 5),
        }
        prior = self.history[-2:]
        self.history.append(values)
        if (
            not word
            or speech < 0.8
            or stop < 0.45
            or family < 0.70
            or binary < 0.70
            or confidence < 0.43
        ):
            return []
        support = [
            a
            for a in prior
            if frames - a["frames"] <= 8
            and key(a["word"]) == key(word)
            and a["confidence"] >= 0.4
            and min(a["family"], a["binary"]) >= 0.62
        ]
        if not support:
            return []
        if (
            self.require_consensus
            and stop < 0.90
            and (len(support) < 2 or min(family, binary) < 0.85)
        ):
            return []
        peaks = max(
            [min(a["family"], a["binary"]) for a in support] + [min(family, binary)]
        )
        if (
            peaks >= 0.91
            and stop >= 0.56
            or len(support) == 2
            and peaks >= 0.8
            and stop >= 0.8
        ):
            return [word]
        return []
