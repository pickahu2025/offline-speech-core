from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Protocol

import numpy as np
import soundfile as sf

from speechlab.core.common import HOP, RATE


@dataclass(slots=True, frozen=True)
class AudioBlock:
    samples: np.ndarray
    sample_offset: int
    valid_samples: int
    sample_rate: int = RATE

    def __post_init__(self) -> None:
        if (
            self.samples.dtype != np.float32
            or self.samples.shape != (HOP, 6)
            or self.sample_offset < 0
            or self.sample_rate != RATE
            or not 0 < self.valid_samples <= HOP
        ):
            raise ValueError("Expected a 320 × 6 float32 block at 16 kHz")
        if not np.isfinite(self.samples).all() or np.any(
            self.samples[self.valid_samples :]
        ):
            raise ValueError("Invalid sample or nonzero padding")

    @property
    def timestamp(self) -> float:
        return self.sample_offset / self.sample_rate


class AudioSource(Protocol):
    def __iter__(self) -> Iterator[AudioBlock]: ...


def frame(samples: np.ndarray, offset: int) -> AudioBlock:
    n = len(samples)
    if n < HOP:
        samples = np.pad(samples, ((0, HOP - n), (0, 0)))
    return AudioBlock(samples, offset, n)


class WavSource:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def __iter__(self) -> Iterator[AudioBlock]:
        with sf.SoundFile(self.path) as src:
            if (src.samplerate, src.channels, src.subtype) != (
                RATE,
                6,
                "PCM_16",
            ) or src.format not in ("WAV", "WAVEX", "FLAC"):
                raise ValueError("Expected six-channel 16 kHz PCM16 WAV or FLAC")
            if not src.frames:
                raise ValueError("Empty recording")
            for i, x in enumerate(
                src.blocks(blocksize=HOP, dtype="float32", always_2d=True)
            ):
                yield frame(x, i * HOP)


def decode(raw: bytes | bytearray, offset: int) -> AudioBlock:
    if len(raw) % 12:
        raise ValueError("Incomplete six-channel sample")
    return frame(
        np.frombuffer(raw, dtype="<i2").reshape(-1, 6) / np.float32(32768), offset
    )


class PcmSource:
    def __init__(self, stream: BinaryIO):
        self.stream = stream

    def __iter__(self) -> Iterator[AudioBlock]:
        offset = 0
        while True:
            pending = bytearray()
            while len(pending) < HOP * 12:
                chunk = self.stream.read(HOP * 12 - len(pending))
                if chunk is None:
                    raise BlockingIOError("PCM input must be blocking")
                if not chunk:
                    break
                pending.extend(chunk)
            if not pending:
                return
            block = decode(pending, offset)
            yield block
            offset += block.valid_samples
            if block.valid_samples < HOP:
                return


class MicrophoneSource:
    def __init__(self, device: int | str | None = None):
        self.device = device

    def __iter__(self) -> Iterator[AudioBlock]:
        import sounddevice as sd

        with sd.RawInputStream(
            samplerate=RATE,
            channels=6,
            dtype="int16",
            blocksize=HOP,
            device=self.device,
        ) as stream:
            offset = 0
            while True:
                raw, overflow = stream.read(HOP)
                if overflow:
                    raise BufferError("Microphone overrun")
                yield decode(bytes(raw), offset)
                offset += HOP


class RealtimeReplay:
    def __init__(self, source: AudioSource, start: float | None = None):
        self.source = source
        self.start = start

    def __iter__(self) -> Iterator[AudioBlock]:
        origin = time.perf_counter() if self.start is None else self.start
        for block in self.source:
            due = origin + (block.sample_offset + block.valid_samples) / RATE
            time.sleep(max(0, due - time.perf_counter()))
            yield block
