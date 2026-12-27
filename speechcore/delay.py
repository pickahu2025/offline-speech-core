"""Estimate a stable playback lag before offline residual suppression."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import correlate
from scipy.special import expit

from .common import HOP, RATE

LIMIT = RATE // 10
MODEL = Path(__file__).with_name("delay_gate.json")
FEATURES = (
    "peak",
    "signed_support",
    "competitor",
    "minimum_support",
    "agreement",
)


def correlation(mic, ref):
    x = mic[LIMIT:].astype(np.float64)
    x -= x.mean()
    y = ref.astype(np.float64)
    y -= y.mean()
    cross = correlate(y, x, mode="valid", method="fft")[::-1]
    energy = np.r_[0.0, np.cumsum(y * y)]
    local = (energy[len(x):] - energy[:-len(x)])[::-1]
    return cross / np.sqrt(np.maximum(1e-18, local * np.sum(x * x)))


def extract(mic, ref):
    if mic.ndim != 1 or mic.shape != ref.shape or len(mic) < RATE:
        raise ValueError("Expected matching mono signals of at least one second")
    if not np.isfinite(mic).all() or not np.isfinite(ref).all():
        raise ValueError("Non-finite input")
    starts = np.linspace(0, len(mic) - RATE // 4, 4, dtype=int)
    curves = np.stack([
        correlation(mic[i:i + RATE // 4], ref[i:i + RATE // 4]) for i in starts
    ])
    avg = curves.mean(0)
    lag = int(np.argmax(np.abs(avg)))
    support = np.sign(avg[lag]) * curves[:, lag]
    distant = np.abs(np.arange(len(avg)) - lag) > 8
    competitor = float(np.abs(avg[distant]).max())
    local_lags = np.argmax(np.abs(curves), axis=1)
    vector = np.array([
        abs(avg[lag]),
        np.mean(np.clip(support, -0.15, 0.15)),
        competitor,
        support.min(),
        np.mean(np.abs(local_lags - lag) <= 2),
    ])
    return lag, vector


@lru_cache(maxsize=1)
def parameters():
    params = json.loads(MODEL.read_text(encoding="utf-8"))
    if params["features"] != list(FEATURES):
        raise ValueError("Unexpected delay model feature order")
    w = np.asarray(params["coefficients"], dtype=float)
    if w.shape != (len(FEATURES) + 1,) or not np.isfinite(w).all():
        raise ValueError("Invalid delay model coefficients")
    return w


def align(mic, ref):
    if len(mic) < RATE or not np.any(ref):
        return ref, {"lag_samples": None, "score": None, "shift_samples": 0}
    lag, vector = extract(mic, ref)
    score = float(expit(np.r_[1.0, vector] @ parameters()))
    shift = lag - HOP if score >= 0.8 else 0
    if shift > 0:
        result = np.pad(ref[:-shift], (shift, 0))
    elif shift < 0:
        result = np.pad(ref[-shift:], (0, -shift))
    else:
        result = ref
    return result, {"lag_samples": lag, "score": round(score, 5), "shift_samples": shift}
