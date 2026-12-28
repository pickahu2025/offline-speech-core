from __future__ import annotations

import time
from collections import Counter, deque
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from threading import Lock

from .worker23 import DecodeWorker, Overloaded


class SerializedOnline:
    def __init__(self, model):
        self.model = model
        self.lock = Lock()

    def create_stream(self):
        with self.lock:
            return self.model.create_stream()

    def is_ready(self, stream):
        with self.lock:
            return self.model.is_ready(stream)

    def decode_stream(self, stream):
        with self.lock:
            return self.model.decode_stream(stream)

    def get_result(self, stream):
        with self.lock:
            return self.model.get_result(stream)


@dataclass
class Batch:
    turns: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    messages: list = field(default_factory=list)


def detach(asr):
    branch = copy(asr)
    branch.router = copy(asr.router)
    branch.large_calls = 0
    branch.decision = {}
    asr.reset()
    return branch


def run_job(fn):
    fn()


class Lane:
    def __init__(self, pipeline, emit, capacity):
        if not (
            pipeline.profile == "balanced"
            and pipeline.context20
            and pipeline.context20.mode == "ambient"
            and pipeline.interrupt == "isolated"
            and pipeline.opening22 == "off"
            and pipeline.rescue18 == "off"
            and pipeline.focus_mode == "off"
            and pipeline.duplex_mode == "array"
            and pipeline.enhance19 == "off"
            and pipeline.cleanup == "off"
            and pipeline.asr.preview_mode == "cascade"
            and not pipeline.early_check
        ):
            raise ValueError("Expected the isolated ambient profile")
        self.asr = pipeline.asr
        self.original = self.asr.online
        self.emit = emit
        self.capacity = capacity
        self.pending = deque()
        self.peak = 0
        self.completed = 0

    def __enter__(self):
        models = {k: SerializedOnline(v) for k, v in self.original.items()}
        self.worker = DecodeWorker(run_job, capacity=self.capacity)
        self.asr.online = models
        return self

    def __exit__(self, typ, value, traceback):
        try:
            self.worker.shutdown()
            if typ is None or typ is Overloaded:
                self.poll(drain=True)
        finally:
            self.asr.online = self.original

    def submit(self, fn, params, trace):
        if len(self.pending) >= self.capacity:
            self.poll()
            if len(self.pending) >= self.capacity:
                raise Overloaded("Pending finals reached capacity")
        batch = Batch()
        engine = detach(self.asr)
        guard = params["guard"]
        if guard:
            frozen = copy(guard)
            frozen.recent = guard.recent.copy()
            params["guard"] = frozen
        buffer = params["buffer"]
        selector = copy(buffer.selector)
        selector.counts = Counter()
        buffer.selector = selector
        job = partial(
            fn,
            **params,
            asr=engine,
            turns=batch.turns,
            trace=batch.trace,
            emit=batch.messages.append,
        )
        future = self.worker.submit(job)
        slot = {}
        trace.append(slot)
        self.pending.append((future, batch, slot, engine, selector))
        self.peak = max(self.peak, len(self.pending))

    def start(self, start_wall, turns, selector):
        self.start_wall = start_wall
        self.turns = turns
        self.selector = selector

    def poll(self, *, drain=False):
        while self.pending and (drain or self.pending[0][0].done()):
            future, batch, slot, engine, selector = self.pending.popleft()
            future.result()
            if len(batch.trace) != 1 or len(batch.turns) > 1:
                raise RuntimeError("Unexpected decoder output")
            slot.update(batch.trace[0])
            self.asr.large_calls += engine.large_calls
            self.selector.counts.update(selector.counts)
            self.completed += 1
            if not batch.turns:
                continue
            turn = batch.turns[0]
            self.turns.append(turn)
            for message in batch.messages:
                now = time.perf_counter() - self.start_wall
                if message["type"] == "interrupt":
                    if "input_s" in slot:
                        message["input_s"] = slot["input_s"]
                    turn.keyword_s = slot["issued_s"] = message["time"] = max(
                        now, message["time"]
                    )
                elif message["type"] == "final":
                    turn.text_s = slot["text_s"] = message["text_s"] = max(
                        now, turn.text_s
                    )
                    message["keyword_s"] = turn.keyword_s
                if self.emit:
                    self.emit(message)
