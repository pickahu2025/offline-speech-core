"""Preserve the order of clause splitting, pauses and waveform conversion."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from .audio_trim import HOP, PCM, convert, trim_prefix
from .normalizer import normalize
from .piper import parameters

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from piper_tts import PiperVoice


def clauses(normalized: str) -> Iterator[str]:
    for clause in re.split(r"(?<=[.!?;])\s+|(?<=,)\s+(?=[^,]{15,}$)", normalized):
        yield from re.split(r"(?<=:)\s+|(?<=,)\s+(?=and\b)", clause)


def stream(
    voice: PiperVoice,
    text: str,
    lang: str,
    *,
    trim: bool = True,
    checkpoint: Callable[[], None] | None = None,
    first_packet: Callable[[], None] | None = None,
) -> Iterator[PCM]:
    normalized = normalize(text, lang)
    config = parameters(text, lang, normalized)
    pause = 0
    for clause in clauses(normalized):
        if checkpoint:
            checkpoint()
        if pause:
            yield np.zeros(pause, dtype="<i2")
        if checkpoint:
            checkpoint()
        for packet in voice.synthesize(clause, syn_config=config):
            if first_packet:
                first_packet()
                first_packet = None
            if checkpoint:
                checkpoint()
            pcm = convert(packet.audio_float_array, packet.sample_rate)
            if trim and pcm.size:
                pcm = trim_prefix(pcm)
                trim = False
            for pos in range(0, len(pcm), HOP):
                if checkpoint:
                    checkpoint()
                yield pcm[pos : pos + HOP]
            if checkpoint:
                checkpoint()
        pause = 1920 if clause.endswith((".", "!", "?")) else 720
