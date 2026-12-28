from __future__ import annotations

import time
from collections.abc import Iterator

from speechlab.audio import AudioBlock, AudioSource
from speechlab.core.common import SEC
from speechlab.core.events import SpeechEvent
from speechlab.detection.endpoint import EndpointDetector
from speechlab.frontend.processor import AudioFrontend
from speechlab.runtime.resources import check_memory
from speechlab.streaming.finalization import TurnFinalizer
from speechlab.streaming.state import Phase, SessionState, TurnState
from speechlab.streaming.stop_listener import StopDetector
from speechlab.streaming.turn_context import retain


class SpeechSession:
    def __init__(self, engine, realtime=False, *, collect=False):
        self.collect = collect
        self.engine = engine
        self.models = engine.pipe
        self.metrics = engine.metrics
        self.realtime = realtime
        self.events: list[SpeechEvent] = []
        self.started = False
        self.closed = False
        self.short = False
        self.flushed = False

    def start(self) -> SpeechSession:
        if self.started or self.closed:
            raise RuntimeError("Session cannot be reused")
        if not self.engine.lock.acquire(blocking=False):
            raise RuntimeError("Speech engine is busy")
        try:
            self.front = AudioFrontend(self.models)
            self.state = SessionState(TurnState.create(self.models))
            self.endpoint = EndpointDetector(self.models.config, self.metrics)
            self.stop = StopDetector(self.models.asr, self.emit)
            self.finalizer = TurnFinalizer(
                self.models, self.front, self.metrics, self.emit
            )
            self.models.asr.reset()
            self.models.asr.decision = {}
            self.models.trace = self.state.trace
            self.wall, self.cpu = time.perf_counter(), time.process_time()
            self.started = True
            return self
        except BaseException:
            self.engine.lock.release()
            raise

    def emit(self, event: dict) -> None:
        self.events.append(SpeechEvent.from_result(event))

    def drain(self) -> tuple[SpeechEvent, ...]:
        events = tuple(self.events)
        self.events.clear()
        if not self.collect:
            self.state.turns.clear()
            self.state.trace.clear()
        return events

    def require_active(self) -> None:
        if not self.started or self.closed or self.flushed:
            raise RuntimeError("No open session")

    def process_block(self, block: AudioBlock) -> tuple[SpeechEvent, ...]:
        self.require_active()
        state = self.state
        if self.short or block.sample_offset != state.sample_offset:
            raise ValueError("Non-contiguous input or data after partial frame")
        self.short = block.valid_samples < len(block.samples)
        state.sample_offset += block.valid_samples
        base = max(
            state.now,
            state.ready,
            time.perf_counter() - self.wall if self.realtime else 0.0,
        )
        tic = time.perf_counter()

        def clock():
            return base + time.perf_counter() - tic

        cpu = time.process_time()
        t = state.turn
        obs = self.front.analyse(block.samples, t)
        self.metrics.front_cpu += time.process_time() - cpu
        front_ms = (time.perf_counter() - tic + SEC) * 1000
        new = self.endpoint.observe(state, block.samples, obs)
        if t.segment.active:
            if not self.front.activity.regular:
                self.front.activity.opened = True
            state.phase = Phase.LISTENING
        issued, partial = self.endpoint.decide(state, obs, new, self.models.asr, clock)
        self.stop.observe(
            state, obs.primary.keyword, partial, self.front.activity.regular, clock
        )
        if t.endpoint:
            self.finish_turn(issued, base, tic)
        else:
            if t.held_at is not None and t.segment.last <= t.held_at:
                state.phase = Phase.CONFIRMING
            if t.draft.eligible(
                t.segment, state.now, t.buffer, t.boundary, t.consensus, t.evidence
            ):
                t.draft.input_s = state.now
                t.draft.capture(t.segment, t.buffer, t.evidence, self.models.asr, clock)
            self.stop.expire(state, base)
        state.ready = clock()
        if self.models.config.telemetry.enabled:
            self.metrics.record(
                front_ms, (base - state.now) * 1000, state.ready - state.now
            )
        return self.drain()

    def finish_turn(self, issued: float, base: float, tic: float) -> None:
        state = self.state
        t = state.turn
        state.phase = Phase.FINALIZING
        state.previous_end = t.segment.last
        self.finalizer.finish(state, issued, base, tic)
        settings = self.models.config.segmentation
        preserved = None
        if settings.carry and t.held_at is not None:
            omitted = state.trace[-1].get("omitted_pause_samples", 0)
            if omitted:
                preserved = retain(t.segment, t.buffer, omitted)
                state.trace[-1]["carried_frames"] = len(preserved[0])
        self.front.activity.reset_turn()
        t.buffer.reset()
        nxt = TurnState.create(self.models, t.buffer)
        if preserved:
            nxt.segment.history.extend(preserved[0])
            nxt.buffer.frames.extend(preserved[1])
            nxt.buffer.count = len(preserved[1])
            if settings.brief_carry:
                nxt.buffer.command_prefix = nxt.buffer.count
            nxt.buffer.raw.extend(list(t.recent_raw)[-nxt.buffer.count :])
        state.turn = nxt
        state.phase = Phase.IDLE

    def flush(self) -> tuple[SpeechEvent, ...]:
        if self.flushed:
            return ()
        self.require_active()
        s = self.state
        if s.turn.segment.active:
            s.phase = Phase.FINALIZING
            self.metrics.release_counts["eof"] += 1
            self.finalizer.finish(s, s.ready, s.ready, time.perf_counter(), True)
        else:
            self.stop.expire(s, s.ready, eof=True)
        self.flushed = True
        s.phase = Phase.IDLE
        return self.drain()

    def process(self, source: AudioSource) -> Iterator[SpeechEvent]:
        self.require_active()
        for block in source:
            yield from self.process_block(block)
        yield from self.flush()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if not self.started:
            return
        try:
            self.state.phase = Phase.CLOSED
            self.metrics.total += self.state.now
            self.metrics.wall += time.perf_counter() - self.wall
            self.metrics.cpu += time.process_time() - self.cpu
            self.models.asr.reset()
            check_memory(self.models.config.resources.asr_memory_mb)
        finally:
            self.engine.lock.release()

    def __enter__(self) -> SpeechSession:
        return self.start()

    def __exit__(self, *args) -> None:
        self.close()
