from __future__ import annotations

import numpy as np
from scipy.fft import irfft

from .common import HOP
from .features import BINS, spectrum
from .frontend import WINDOW

CHANNELS = 13


def transform(x):
    if x.ndim != 2 or x.shape[1] != 6 or len(x) == 0:
        raise ValueError("Six channels required")
    return spectrum(np.pad(x[:, 1:], ((HOP, (-len(x)) % HOP + HOP), (0, 0))))


def restore(y, n):
    if y.shape != (1 + (n + HOP - 1) // HOP, BINS):
        raise ValueError("Unexpected spectrogram")
    frames = irfft(y, axis=-1) * WINDOW
    return (frames[:-1, HOP:] + frames[1:, :HOP]).reshape(-1)[:n]


def design(z):
    past = np.pad(z, ((4, 0), (0, 0), (0, 0)))
    return np.concatenate(
        [
            z[:, :4],
            past[3:-1, :4],
            *[past[4 - i : 4 - i + len(z), 4:] for i in range(5)],
        ],
        axis=1,
    ).transpose(2, 0, 1)


def covariance(paths):
    import soundfile as sf

    from .common import RATE

    cov = np.zeros((BINS, CHANNELS, CHANNELS), dtype="complex128")
    count = 0
    for p in paths:
        x, sr = sf.read(p, dtype="float32")
        if sr != RATE:
            raise ValueError("Unexpected rate")
        z = transform(x)
        for t in range(0, len(z), 128):
            left = max(0, t - 4)
            matrix = design(z[left : t + 128])[:, t - left :]
            cov += matrix.conj().transpose(0, 2, 1) @ matrix
            count += matrix.shape[1]
    if not count:
        raise ValueError("No calibration files")
    return cov / count


def train(near, robot):
    noise = sum(
        r / r[:, :4, :4].trace(axis1=1, axis2=2).real.mean() for r in robot
    ) / len(robot)
    speech = near / near[:, :4, :4].trace(axis1=1, axis2=2).real.mean()
    total = speech + 10 * noise
    regularizer = np.maximum(1e-8, 0.00005 * total.trace(axis1=1, axis2=2).real)
    w = np.linalg.solve(
        total + regularizer[:, None, None] * np.eye(CHANNELS),
        speech[:, :, :4].mean(2, keepdims=True),
    )
    return w[:, :, 0].astype("complex64")


def filter_spectra(z, weights):
    if weights.shape != (BINS, CHANNELS) or not np.isfinite(weights).all():
        raise ValueError("Bad filter")
    return np.einsum("ftc,fc->tf", design(z), weights)


class CausalFilter:
    def __init__(self, weights):
        if weights.shape != (BINS, CHANNELS) or not np.isfinite(weights).all():
            raise ValueError("Invalid Wiener coefficients")
        self.weights = weights
        self.last = np.zeros((4, BINS), "F")
        self.reference = np.zeros((5, BINS), "F")

    def push(self, frame):
        self.reference[1:] = self.reference[:-1]
        self.reference[0] = frame[4]
        stack = np.vstack((frame[:4], self.last, self.reference))
        self.last = frame[:4].copy()
        return np.einsum("cf,fc->f", stack, self.weights)

    def select(self, frame, original):
        signal = self.push(frame)
        return signal if np.max(abs(self.reference)) > 0.003 else original


def attach(pipe, path):
    from .features import SpatialFilter

    weights = np.load(path, allow_pickle=False)
    detector = pipe.detector

    class Front(SpatialFilter):
        def __init__(self):
            super().__init__(detector.weights)
            self.wiener = CausalFilter(weights)

        def analyse(self, block):
            features, original = super().analyse(block)
            return features, self.wiener.select(self.spectra[0], original)

    class Filtered:
        fingerprint = detector.fingerprint
        data = detector.data

        def stream(self, adaptive=False):
            stream = detector.stream(adaptive)
            stream.front = Front()
            return stream

    pipe.detector = Filtered()
