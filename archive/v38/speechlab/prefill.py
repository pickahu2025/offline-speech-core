from __future__ import annotations

import numpy as np


class Prefill:
    def __init__(self, mode):
        if mode not in ("early", "deferred", "guarded"):
            raise ValueError("Invalid prefill mode")
        self.mode = mode
        self.audio = None
        self.invalid = False
        self.outputs = None
        self.last = None
        self.branch = None
        self.key = None
        self.started = None
        self.finished = None

    @staticmethod
    def signature(evidence):
        return tuple(
            sorted(group.items())
            for group in (evidence.neural, evidence.partial, evidence.accepted)
        )

    def eligible(self, seg, now, buffer, turn, consensus, evidence):
        if self.audio is not None or not seg.active or now - seg.last < 0.08 - 1e-6:
            return False
        if self.mode == "guarded" and (
            consensus.stop >= 0.3
            or evidence.neural
            or evidence.partial
            or (consensus.playback and seg.last - seg.start < 1.65)
        ):
            return False
        return (
            buffer.confirmed
            and turn.present >= 5
            and min(turn.quiet, consensus.silence) >= 2
            and not evidence.accepted
            and seg.last - seg.start >= 0.26 - 1e-6
        )

    def capture(self, seg, buffer, evidence, asr, clock):
        other = buffer.select(seg.frames, evidence, seg.last - seg.start, detached=True)
        if other is None:
            trim = buffer.trim(len(seg.frames))
            votes = buffer.primary_votes if trim else asr.votes
            source = np.concatenate(seg.frames[trim:])
        else:
            votes = buffer.votes
            source = other
        if votes[1] > votes[0] * 2:
            return
        self.last = seg.last
        self.branch = other is not None
        self.key = self.signature(evidence)
        self.audio = source
        if self.mode in ("early", "guarded"):
            self.started = clock()
            self.outputs = asr.router.encoder.infer(source)
            self.finished = clock()

    def observe(self, seg, turn, consensus):
        if self.audio is not None and (
            self.last != seg.last or turn.quiet == 0 or consensus.silence == 0
        ):
            self.invalid = True

    def matches(self, seg, audio, other, evidence):
        return (
            self.audio is not None
            and not self.invalid
            and seg.last == self.last
            and (other is not None) == self.branch
            and self.key == self.signature(evidence)
            and np.array_equal(audio[: len(self.audio)], self.audio)
        )

    def trace(self, used):
        return {
            "mode": self.mode,
            "used": used,
            "start_s": self.started,
            "end_s": self.finished,
        }
