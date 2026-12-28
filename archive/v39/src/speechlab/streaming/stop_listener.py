from speechlab.detection.evidence import Evidence
from speechlab.streaming.segment import Turn


class StopDetector:
    def __init__(self, asr, emit):
        self.asr = asr
        self.emit = emit

    def observe(self, state, neural, partial, regular, clock):
        t = state.turn
        t.evidence.observe(state.now, neural, partial, True)
        if t.segment.active and regular and not t.endpoint and t.evidence.at is None:
            detected = t.probe.probe(
                len(t.segment.frames), self.asr, t.consensus, shadow=False
            )
            t.evidence.accept(detected, "stream_kws", clock(), self.emit)

    def expire(self, state, base, *, eof=False):
        t = state.turn
        e = t.evidence
        if (
            t.segment.active
            or not e.neural
            or (not eof and state.now - max(e.neural.values()) <= 0.30)
        ):
            return
        state.trace.append(e.trace())
        if e.at is not None:
            state.turns.append(
                Turn(
                    min(e.neural.values()),
                    state.now,
                    "",
                    "none",
                    base,
                    base,
                    list(e.accepted),
                    e.at,
                )
            )
        t.evidence = Evidence()
