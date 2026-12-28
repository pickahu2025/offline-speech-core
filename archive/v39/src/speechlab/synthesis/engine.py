"""One cancellable speech request per engine with atomic WAV output."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from time import perf_counter, process_time
from typing import TYPE_CHECKING

from .normalizer import normalize
from .piper import load_voices

if TYPE_CHECKING:
    from piper_tts import PiperVoice

    from speechlab.core.config import Config

    from .audio_trim import PCM


class SynthesisCancelled(RuntimeError):
    """A stop request interrupted production of further audio."""


class SpeechSynthesizer:
    def __init__(self, config: Config) -> None:
        from speechlab.runtime.resources import check_memory, configure

        if (
            config.synthesis.engine != "piper"
            or config.synthesis.profile != "precise_trim"
        ):
            raise ValueError("Only Piper precise_trim is supported")
        configure(config.resources.tts_cpu_cores)
        from .chunking import stream

        self._stream = stream
        self._cancel = Event()
        self._guard = Lock()
        self._voices = load_voices(config)
        self._memory_limit = config.resources.tts_memory_mb
        check_memory(self._memory_limit)

    @classmethod
    def from_config(cls, path: str | Path) -> SpeechSynthesizer:
        from speechlab.core.config import load_config

        return cls(load_config(Path(path)))

    def cancel(self) -> None:
        self._cancel.set()

    def _checkpoint(self) -> None:
        if self._cancel.is_set():
            raise SynthesisCancelled("Speech request cancelled")

    def _voice(self, lang: str) -> PiperVoice:
        if lang not in self._voices:
            raise ValueError("Synthesis language must be ru or en")
        return self._voices[lang]

    def phoneme_trace(self, text: str, lang: str) -> str:
        normalized = normalize(text, lang)
        return " | ".join("".join(p) for p in self._voice(lang).phonemize(normalized))

    @contextmanager
    def _request(self) -> Iterator[None]:
        if not self._guard.acquire(blocking=False):
            raise RuntimeError("Another speech request is active")
        try:
            self._cancel.clear()
            yield
        finally:
            self._guard.release()

    def _generate(
        self, text: str, lang: str, first_packet: Callable[[], None] | None = None
    ) -> Iterator[PCM]:
        yield from self._stream(
            self._voice(lang),
            text,
            lang,
            checkpoint=self._checkpoint,
            first_packet=first_packet,
        )
        self._checkpoint()

    def stream(self, text: str, lang: str) -> Iterator[PCM]:
        from speechlab.runtime.resources import check_memory

        with self._request():
            yield from self._generate(text, lang)
            check_memory(self._memory_limit)

    def say(self, text: str, lang: str, output: Path) -> dict[str, float]:
        import soundfile as sf

        from speechlab.runtime.resources import check_memory

        from .audio_trim import RATE

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with (
            self._request(),
            NamedTemporaryFile(
                dir=output.parent, suffix=".wav", delete=False
            ) as temporary,
        ):
            staging = Path(temporary.name)
            try:
                with sf.SoundFile(
                    temporary,
                    mode="w",
                    format="WAV",
                    samplerate=RATE,
                    channels=1,
                    subtype="PCM_16",
                ) as audio:
                    stats = self._render(text, lang, audio.write)
                temporary.close()
                self._checkpoint()
                stats["peak_mib"] = check_memory(self._memory_limit)
                staging.replace(output)
            finally:
                staging.unlink(missing_ok=True)
        return stats

    def _render(
        self, text: str, lang: str, write: Callable[[PCM], None]
    ) -> dict[str, float]:
        import numpy as np

        from .audio_trim import RATE

        started = perf_counter()
        cpu = process_time()
        packet_time: float | None = None
        signal_time: float | None = None
        samples = leading = 0

        def on_packet() -> None:
            nonlocal packet_time
            packet_time = perf_counter() - started

        for block in self._generate(text, lang, first_packet=on_packet):
            if signal_time is None:
                active = np.flatnonzero(np.abs(block.astype(np.int32)) > 100)
                if active.size:
                    signal_time = perf_counter() - started
                    leading = samples + int(active[0])
            write(block)
            samples += block.size
        if packet_time is None or signal_time is None:
            raise ValueError("No audible audio for the supplied text")
        wall = perf_counter() - started
        duration = samples / RATE
        return {
            "first_packet_s": packet_time,
            "first_s": signal_time,
            "leading_s": leading / RATE,
            "audible_estimate_s": signal_time + leading / RATE,
            "duration_s": duration,
            "wall_s": wall,
            "cpu_s": process_time() - cpu,
            "rtf": wall / duration,
        }
