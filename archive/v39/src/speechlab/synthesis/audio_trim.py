"""Convert one Piper packet to mono PCM and preserve quiet consonant onsets."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

RATE = 16000
HOP = 320
PCM = NDArray[np.int16]


def trim_prefix(pcm: PCM) -> PCM:
    reserve = RATE * 40 // 1000
    prefix = pcm[: RATE // 2]
    active = np.flatnonzero(np.abs(prefix.astype(np.int32)) > 16)
    if not active.size:
        return pcm
    return pcm[max(0, int(active[0]) - reserve) :]


def convert(samples: NDArray[np.float32], sample_rate: int) -> PCM:
    if not samples.size:
        return np.empty(0, dtype="<i2")
    if samples.ndim != 1 or not np.isfinite(samples).all() or sample_rate <= 0:
        raise ValueError("Invalid voice model output")
    pcm = resample_poly(samples, RATE, sample_rate)
    return np.clip(pcm * 32767, -32768, 32767).astype("<i2")
