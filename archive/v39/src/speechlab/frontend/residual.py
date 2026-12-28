from __future__ import annotations

import numpy as np
from scipy.fft import irfft
from scipy.ndimage import uniform_filter1d

from speechlab.core.common import HOP
from speechlab.frontend.constants import WINDOW
from speechlab.frontend.features import EXPAND, POOL, spectrum


def _estimate(signal, reference):
    first = np.arange(len(signal)) // 5 % 2 == 0
    energy = np.abs(signal) ** 2
    expected = energy[first].sum(0) * energy[~first].sum(0)
    projection = np.zeros_like(signal)
    confidence = np.zeros(signal.shape[1], dtype="f")
    for lag in (1, 2):
        ref = reference[4 - lag : -lag]
        power = np.abs(ref) ** 2
        cross = signal * ref.conj()
        a, b = cross[first].sum(0), cross[~first].sum(0)
        p, q = power[first].sum(0), power[~first].sum(0)
        coherence = (a.real * b.real + a.imag * b.imag) / np.sqrt(
            (expected + 1e-10) * (p + 1e-4) * (q + 1e-4)
        )
        score = uniform_filter1d(coherence, 5)
        update = score > confidence
        confidence[update] = score[update]
        h = (a + b) / (p + q + 1e-4)
        projection[:, update] = ref[:, update] * h[update]
    return projection, confidence


def _envelope(signal, playback):
    p = (np.abs(signal) ** 2) @ POOL
    q = (np.abs(playback) ** 2) @ POOL
    r = 0.45 * q[3:-1] + 0.35 * q[2:-2] + 0.15 * q[1:-3] + 0.05 * q[:-4]
    x = np.log(p + 1e-6)
    y = np.log(r + 1e-6)
    inside = slice(5, -2)
    x -= x[inside].mean(0)
    y -= y[inside].mean(0)
    cross = (x[inside] * y[inside]).sum(0)
    energy = (y[inside] * y[inside]).sum(0) + 1e-4
    coherence = cross / np.sqrt(energy * ((x[inside] * x[inside]).sum(0) + 1e-4))
    trust = np.clip((coherence - 0.25) / 0.40, 0, 1)
    trust *= np.clip((energy / len(y[inside]) - 0.5) / 1.5, 0, 1)
    trust *= np.clip((np.mean(coherence) - 0.12) / 0.28, 0, 1)
    trust *= min(1.0, len(y[inside]) / 40)
    estimate = y * np.clip(cross / energy, 0, 1.25)
    ratio = np.exp(np.minimum(estimate - x, 0))
    return (trust * ratio * (r / (r + 0.001))) @ EXPAND


def suppress(audio, reference, strength=1.0):
    x = np.asarray(audio, dtype="f")
    ref = np.asarray(reference, dtype="f")
    if x.ndim != 1 or ref.shape != x.shape:
        raise ValueError("Expected equally sized mono audio and playback reference")
    if not 0 <= strength <= 1 or not np.isfinite(x).all() or not np.isfinite(ref).all():
        raise ValueError("Expected finite audio and strength in [0, 1]")
    if not strength or len(x) < 15 * HOP or np.max(np.abs(ref)) < 0.0005:
        return x
    pad = (-len(x)) % HOP + HOP
    observed = spectrum(np.pad(x, (HOP, pad)))
    playback = spectrum(np.pad(ref, (HOP, pad)))
    history = np.pad(playback, ((4, 0), (0, 0)))
    echo, coherence = _estimate(observed, history)
    trust = np.clip((coherence - 0.10) / 0.40, 0, 1)
    aligned = (observed.conj() * echo).real / (np.abs(observed) ** 2 + 1e-6)
    mask = trust * np.clip(aligned, 0, 1)
    mask = np.maximum(mask, 0.95 * _envelope(observed, history) * (1 - trust))
    removed = irfft(observed * mask, axis=-1) * WINDOW
    correction = (removed[1:, :HOP] + removed[:-1, HOP:]).ravel()[: len(x)]
    return x - np.float32(0.90 * strength) * correction
