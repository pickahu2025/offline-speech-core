"""Single-stream STOP publication alongside synchronous briefcarry decoding."""

from __future__ import annotations

import math
import time

from .recognition import STOP

PAIR_SECONDS = 1.0


class Listener:
    def __init__(self, model=None, emit=None):
        self.stream = model.stream() if model is not None else None
        self.source = model.source if model is not None else None
        self.emit = emit
        self.now = 0.0
        self.start_wall = None
        self.events = []
        self.published = []
        self._pending = []

    def start(self, start_wall):
        if self.start_wall is not None or not math.isfinite(start_wall):
            raise ValueError("Expected one start per audio stream")
        self.start_wall = start_wall

    def push(self, spectrum, now):
        if self.start_wall is None or not math.isfinite(now) or now <= self.now:
            raise ValueError("Expected increasing input times after start")
        self.now = now
        result = self.stream.push(spectrum) if self.stream is not None else None
        if result is not None:
            word, confidence = result
            if word not in STOP:
                raise ValueError("Unexpected CNN keyword")
            self._stop(
                {
                    "type": "interrupt",
                    "source": self.source,
                    "words": [word],
                    "confidence": float(confidence),
                },
                "cnn",
            )

    def forward(self, message):
        if message["type"] == "interrupt" and STOP.intersection(message["words"]):
            self._stop(message, "native")
        elif self.emit is not None:
            self.emit(message)

    def _stop(self, message, line):
        if self.start_wall is None or not self.now:
            raise ValueError("Missing audio input")
        self._pending = [
            event
            for event in self._pending
            if self.now - event["input_s"] < PAIR_SECONDS - 1e-9
        ]
        pure = set(message["words"]) <= STOP
        prior = next(
            (e for e in reversed(self._pending) if e["line"] != line and pure), None
        )
        issued = time.perf_counter() - self.start_wall
        if line == "cnn":
            message.update(time=issued, issued_s=issued, input_s=self.now)
        event = {
            **message,
            "words": list(message["words"]),
            "id": len(self.events),
            "line": line,
            "input_s": self.now,
            "issued_s": issued,
            "suppressed": prior is not None,
            "reason": "confirmation" if prior else "published",
            "paired_with": prior["id"] if prior else None,
        }
        self.events.append(event)
        if prior is not None:
            self._pending.remove(prior)
            return
        if pure:
            self._pending.append(event)
        self.published.append(event)
        if self.emit is not None:
            self.emit(message)
