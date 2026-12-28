from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from speechlab.core.common import RATE
from speechlab.detection.boundary import TurnState as BoundaryState
from speechlab.detection.duplex import Consensus
from speechlab.detection.evidence import Evidence
from speechlab.detection.stop import Interrupt
from speechlab.frontend.loopback import ReferenceStream
from speechlab.streaming.context_buffer import ContextBuffer
from speechlab.streaming.prefill import Prefill
from speechlab.streaming.recovery import Agreement
from speechlab.streaming.segment import Segmenter, Turn


class Phase(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    CONFIRMING = "confirming_end"
    FINALIZING = "finalizing"
    CLOSED = "closed"


@dataclass(slots=True)
class TurnState:
    segment: Segmenter
    buffer: ContextBuffer
    draft: Prefill
    reference: ReferenceStream
    evidence: Evidence = field(default_factory=Evidence)
    consensus: Consensus = field(default_factory=Consensus)
    boundary: BoundaryState = field(default_factory=BoundaryState)
    agreement: Agreement = field(default_factory=Agreement)
    probe: Interrupt = field(default_factory=Interrupt)
    recent_raw: deque = field(default_factory=lambda: deque(maxlen=5))
    held_at: float | None = None
    held_frames: int = 0
    endpoint: str = ""

    @classmethod
    def create(cls, models, buffer=None):
        config = models.config
        return cls(
            Segmenter(config.segmentation.endpoint_ms),
            buffer
            if buffer is not None
            else ContextBuffer(config.segmentation.sensitive, models.context),
            Prefill(config.recognition.prefill),
            ReferenceStream(models.asr.online["ru"]),
        )


@dataclass(slots=True)
class SessionState:
    turn: TurnState
    phase: Phase = Phase.IDLE
    sample_offset: int = 0
    previous_end: float | None = None
    ready: float = 0.0
    turns: list[Turn] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def now(self) -> float:
        return self.sample_offset / RATE
