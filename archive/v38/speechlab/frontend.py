from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .common import HOP, RATE

WINDOW = np.sin(np.pi * (np.arange(2 * HOP) + 0.5) / (2 * HOP)).astype(np.float32)
FREQ = np.fft.rfftfreq(2 * HOP, 1 / RATE)
EQ = np.interp(
    FREQ, [0, 75, 150, 500, 2500, 5000, 8000], [0, 0.06, 0.88, 1, 1.35, 1, 0.5]
).astype("f")
BANDS = np.array([4, 10, 18, 30, 46, 68, 100, 145, 210])
TAPS = 5


def blocks(path: Path):
    from .runtime27 import PCMSource

    if isinstance(path, PCMSource):
        yield from path
        return
    with sf.SoundFile(path) as f:
        if (f.samplerate, f.channels, f.subtype) != (RATE, 6, "PCM_16"):
            raise ValueError(f"Expected six channels of PCM16 at 16 kHz in {path}")
        for x in f.blocks(blocksize=HOP, dtype="float32", always_2d=True):
            n = len(x)
            if n != HOP:
                x = np.pad(x, ((0, HOP - n), (0, 0)))
            yield x, n


def predictors(spectrum, history):
    raw = spectrum[:, :4]
    mean = raw.mean(1)
    history[:, 1:] = history[:, :-1].copy()
    history[:, 0] = spectrum[:, 4]
    return mean, np.column_stack((history, raw[:, :3] - raw[:, 3:4]))


def fit_echo(folder: Path):
    cov = np.zeros((HOP + 1, TAPS + 4, TAPS + 4), np.complex128)
    for path in sorted(folder.glob("rec_v*.wav")):
        history = np.zeros((HOP + 1, TAPS), np.complex64)
        previous = np.zeros((HOP, 5), np.float32)
        batch = []
        for block, _ in blocks(path):
            x = block[:, 1:]
            spectrum = np.fft.rfft(np.vstack((previous, x)) * WINDOW[:, None], axis=0)
            previous = x
            mean, features = predictors(spectrum, history)
            batch.append(np.column_stack((features, mean)))
            if len(batch) == 128:
                a = np.stack(batch, axis=1)
                cov += a.conj().transpose(0, 2, 1) @ a
                batch.clear()
    if not cov.any():
        raise ValueError("No calibration audio in robot_dev")
    scale = cov[:, -1, -1].real
    reg = np.array([0.004] * TAPS + [0.055] * 3)
    matrix = cov[:, :-1, :-1] + (scale[:, None, None] + 1e-6) * np.diag(reg)
    return np.linalg.solve(matrix, cov[:, :-1, -1:]).squeeze(-1).astype(np.complex64)


def log_bands(power):
    return np.log(1e-8 + np.add.reduceat(power, BANDS, axis=-1)).ravel()


class FrontEnd:
    def __init__(self, weights):
        self.weights = weights
        self.prev = np.zeros((HOP, 5), "f")
        self.tail = np.zeros(HOP, "f")
        self.ref = np.zeros((HOP + 1, TAPS), np.complex64)
        self.echo = 0
        self.envelope = 0.018
        self.smooth = None

    def push(self, block):
        x = block[:, 1:]
        spec = np.fft.rfft(np.vstack((self.prev, x)) * WINDOW[:, None], axis=0)
        self.prev = x.copy()
        mean, predictors_now = predictors(spec, self.ref)
        self.echo = 12 if np.max(np.abs(x[:, 4])) > 0.0005 else max(0, self.echo - 1)
        enhanced = mean.copy()
        if self.echo:
            enhanced -= (predictors_now * self.weights).sum(1)
        powers = (
            np.abs(np.stack([mean, enhanced, spec[:, 4], spec[:, 0] - spec[:, 2]])) ** 2
        )
        bands = log_bands(powers)
        self.smooth = (
            bands if self.smooth is None else 0.82 * self.smooth + 0.18 * bands
        )
        features = np.concatenate((bands, self.smooth))
        floor = 0.00035
        interference = 0.08 * powers[0] + 0.012 * powers[3] if self.echo else 0
        gain = ((powers[1] + 0.00001) / (powers[1] + interference + floor)) ** 0.75
        signal = np.fft.irfft(enhanced * EQ * gain) * WINDOW
        audio = signal[:HOP] + self.tail
        self.tail = signal[HOP:]
        level = np.sqrt(audio @ audio / HOP)
        self.envelope = max(0.98 * self.envelope, float(level))
        audio = np.tanh(audio * min(12, 0.16 / max(self.envelope, 0.001)))
        return audio.astype("f", copy=False), features


class VoiceDetector:
    def __init__(self, state):
        self.offset = state["mean"]
        self.scale = state["scale"]
        self.layers = [(state[f"w{i}"], state[f"b{i}"]) for i in range(3)]

    def __call__(self, features):
        value = (features - self.offset) / self.scale
        for weights, bias in self.layers[:-1]:
            value = np.maximum(0, value @ weights + bias)
        w, b = self.layers[-1]
        return float(1 / (1 + np.exp(-np.clip((value @ w + b)[0], -50, 50))))
