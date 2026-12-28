from __future__ import annotations

import numpy as np

from .features import BANDS, BINS, EXPAND, POOL


def enhance(spectra, spatial, residual, scores):
    if (
        spectra.shape != (5, BINS)
        or spatial.shape != (BINS,)
        or residual.shape != (BINS,)
        or scores.shape != (BANDS + 3,)
    ):
        raise ValueError("Mismatched array or duplex frame")
    combined = 0.5 * (spatial + residual)
    microphones = spectra[:4]
    mean = microphones.mean(0)
    power = np.abs(spectra) ** 2
    raw = power[:4].mean(0)
    ref = power[4]
    common, total, playback, removed, remaining = (
        np.stack(
            (
                np.abs(mean) ** 2,
                raw,
                ref,
                np.abs(mean - combined) ** 2,
                np.abs(combined) ** 2,
            )
        )
        @ POOL
    )
    coherence = np.minimum(common / (total + 1e-6), 1)
    reference_share = playback / (playback + remaining + 0.003)
    removed_share = removed / (removed + remaining + 1e-4)
    echo = np.sqrt(reference_share * removed_share) * (1 - 0.5 * coherence)
    speech = np.clip(scores[:BANDS], 0, 1)
    stop = np.clip(scores[BANDS + 2], 0, 1)
    suppression = 0.85 * (1 - speech) * (1 - 0.75 * stop) * echo
    return combined * (1 - suppression @ EXPAND)
