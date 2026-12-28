from __future__ import annotations

import time
from contextlib import contextmanager

from .common import RATE
from .interrupt import snapshot
from .prefill import Prefill
from .recognition import stops, words


def evaluate(engine, language, audio, origin):
    started = time.perf_counter() - origin
    if language == "en":
        stream = engine.create_stream()
        stream.accept_waveform(RATE, audio)
        engine.decode_stream(stream)
        output = stream.result.text.strip()
    else:
        output = engine.infer(audio)
    return output, started, time.perf_counter() - origin


class Forecast(Prefill):
    def __init__(self, executor, origin):
        super().__init__("deferred")
        self.executor = executor
        self.origin = origin
        self.future = None
        self.job = None

    def attempt(self, seg, now, buffer, evidence, asr):
        if (
            self.audio is not None
            or not seg.active
            or not buffer.long
            or seg.last - seg.start < 1.65
            or now - seg.last < 0.08 - 1e-6
            or evidence.accepted
            or evidence.partial
            or evidence.neural
        ):
            return
        audio = buffer.select(seg.frames, evidence, seg.last - seg.start, detached=True)
        if audio is None:
            return
        _, _, english, _, _ = asr.preview.predict(snapshot(asr.prefix))
        self.language = "en" if english >= 0.75 else "ru"
        self.audio = audio
        self.branch = True
        self.key = self.signature(evidence)
        self.last = seg.last
        self.input_s = now
        self.job = (
            asr.large if self.language == "en" else asr.router.encoder,
            self.language,
            audio,
            self.origin,
        )
        if self.executor is not None:
            self.future = self.executor.submit(evaluate, *self.job)

    @contextmanager
    def bind(self, asr, seg, audio, other, evidence, clock):
        if self.audio is None:
            yield
            return
        matched = self.matches(seg, audio, other, evidence)
        data = clock["overlap"] = {
            "mode": "early" if self.future is not None else "late",
            "language": self.language,
            "captured_s": self.input_s,
            "prefix_samples": len(self.audio),
            "total_samples": len(audio),
            "used": False,
            "matched": matched,
        }
        if self.future is not None:
            result = self.future.result()
        elif matched:
            result = evaluate(*self.job)
        else:
            yield
            return
        value, data["started_s"], data["finished_s"] = result
        if self.language == "en":
            asr.large_calls += 1
        if not matched:
            yield
            return
        if self.language == "ru":
            asr.router.used_prefill = False
            asr.router.prepared = (audio, value, self.audio)
        elif words(value) and not stops(value):
            asr.english_draft = (audio, value, data)
        try:
            yield
        finally:
            if self.language == "ru":
                data["used"] = asr.router.used_prefill
                asr.router.prepared = None
            else:
                asr.english_draft = None
