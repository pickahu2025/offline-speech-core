"""Publish real-time stops without altering the recognizer's routing or endpoint."""

from __future__ import annotations

import time

from .pipeline import prediction
from .probe24 import Probe
from .recognition import STOP


def load(models):
    return Probe(models)


class Listener:
    def __init__(self, model, emit):
        self.stream = model.stream()
        self.source = model.source
        self.emit = emit
        self.input_s = 0.0
        self.events = []
        self.published = []

    def start(self, start):
        self.start_wall = start

    def push(self, spectrum, now):
        self.input_s = now
        result = self.stream.push(spectrum)
        if result is not None:
            word, confidence = result
            self.forward(
                {
                    "type": "interrupt",
                    "source": self.source,
                    "confidence": confidence,
                    "words": [word],
                }
            )

    def forward(self, message):
        if message["type"] == "interrupt" and set(message["words"]) & STOP:
            now = time.perf_counter() - self.start_wall
            received = message.get("input_s", self.input_s)
            suppressed = any(abs(received - prior) < 1.0 for prior in self.published)
            message = {**message, "time": now, "input_s": received}
            self.events.append({**message, "suppressed": suppressed})
            if suppressed:
                return
            self.published.append(received)
        if self.emit:
            self.emit(message)


def process(pipe, path, model, emit=None, *, background=True):
    if not background:
        raise ValueError("Only real-time background processing is supported")
    listener = Listener(model, emit)
    turns = pipe.process_background(path, emit=listener.forward, listener=listener)
    return turns, listener.events


def forecast(key, turns, events, gate):
    row = prediction(key, turns, address=True, gate=gate)
    return combine(row, events)


def combine(original, events):
    row = dict(original)
    signals = [event for event in events if not event["suppressed"]]
    if signals:
        words = [w for e in signals for w in e["words"]]
        words.extend(w for w in row["keywords"].split(";") if w)
        row["keywords"] = ";".join(dict.fromkeys(words))
        row["keyword_s"] = round(min(e["time"] for e in signals), 5)
        row["addressed"] = "yes"
    return row
