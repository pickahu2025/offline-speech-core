from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from speechlab.core.config import Config, load_config, validate_config
from speechlab.runtime.resources import check_memory, configure

if TYPE_CHECKING:
    from speechlab.audio import AudioSource
    from speechlab.streaming.segment import Turn
    from speechlab.streaming.session import SpeechSession


class Recording(list):
    def __init__(self, turns: list[Turn], trace: list[dict]):
        super().__init__(turns)
        self.trace = trace


class SpeechEngine:
    def __init__(self, config: Config):
        validate_config(config)
        configure(config.resources.asr_cpu_cores)
        from speechlab.runtime.factory import PipelineFactory
        from speechlab.runtime.telemetry import Telemetry

        self.config = config
        self.lock = Lock()
        self.metrics = Telemetry()
        self.pipe = PipelineFactory(config)
        self.pipe.trace = []
        check_memory(config.resources.asr_memory_mb)

    @classmethod
    def from_config(cls, path: str | Path = "configs/default.toml") -> SpeechEngine:
        return cls(load_config(path))

    def new_session(self, *, realtime: bool = False) -> SpeechSession:
        from speechlab.streaming.session import SpeechSession

        return SpeechSession(self, realtime)

    def process(
        self, path: str | Path | AudioSource, *, realtime: bool = True
    ) -> list[Turn]:
        from speechlab.audio import RealtimeReplay, WavSource

        source = WavSource(path) if isinstance(path, (str, Path)) else path
        from speechlab.streaming.session import SpeechSession

        with SpeechSession(self, realtime, collect=True) as session:
            if realtime:
                source = RealtimeReplay(source, session.wall)
            for _ in session.process(source):
                pass
            return Recording(session.state.turns, session.state.trace)

    def row(self, key: str, turns: list[Turn]) -> dict:
        from speechlab.recognition.language_fallback import fallback
        from speechlab.streaming.segment import prediction

        return fallback(
            prediction(key, turns, address=True, gate=self.config.addressing.enabled),
            turns.trace if isinstance(turns, Recording) else [],
        )

    def stats(self) -> dict:
        return self.metrics.report()
