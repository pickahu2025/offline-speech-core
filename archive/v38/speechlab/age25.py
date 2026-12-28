from __future__ import annotations

import numpy as np
from scipy.fft import dct, irfft
from scipy.ndimage import maximum_filter1d

from .common import HOP, RATE
from .features import BINS, POOL, TAPS, WINDOW, analyse, spectrum
from .preview import PreviewEncoder
from .recognition import ZIPFORMER
from .router import digest

GROUPS = ("ru/adult", "ru/teen", "en/adult", "en/child")


def clean_voice(x, weights):
    if x.ndim != 2 or x.shape[1] != 6 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite six-channel audio")
    y = np.pad(x[:, 1:], ((HOP, HOP + (-len(x)) % HOP), (0, 0)))
    spec = spectrum(y)
    _, clean, _, _ = analyse(spec, np.zeros((TAPS - 1, BINS), "F"), weights)
    power = abs(clean) ** 2
    far = abs(spec[:, -1]) ** 2
    floor = np.percentile(power, 20, axis=0).astype("f")
    noise = floor + 0.05 * maximum_filter1d(far, 5, axis=0)
    gain = power / (power + noise + 1e-7)
    signal = clean * gain
    voiced = (abs(signal[:, 4:145]) ** 2).mean(1)
    keep = np.flatnonzero(voiced > max(np.percentile(voiced, 90) * 0.1, 1e-8))
    if len(keep):
        signal = signal[max(0, keep[0] - 6) : keep[-1] + 7]
    windows = irfft(signal, axis=1) * WINDOW
    audio = np.concatenate(
        (
            windows[0, :HOP],
            (windows[:-1, HOP:] + windows[1:, :HOP]).ravel(),
            windows[-1, HOP:],
        )
    )
    audio = np.clip(audio * min(40, 0.05 / max(1e-7, audio.std())), -1, 1)
    return audio, signal


class Extractor:
    def __init__(self, models):
        if (
            digest(models / "frontend.npz") != ECHO_SHA
            or digest(models / ZIPFORMER / "encoder.int8.onnx") != ENCODER_SHA
        ):
            raise ValueError("Unexpected age feature model")
        with np.load(models / "frontend.npz", allow_pickle=False) as archive:
            self.echo = archive["echo"]
        self.encoder = PreviewEncoder(models)

    def __call__(self, x):
        audio, spectrum = clean_voice(x, self.echo)
        stream = self.encoder.stream()
        stream.push(audio)
        return np.concatenate((stream.finish(), acoustics(spectrum)))


def acoustics(spec):
    power = abs(spec) ** 2
    energy = power[:, 4:145].sum(1)
    loudest = np.argsort(energy)[-max(1, len(energy) // 3) :]
    bands = np.log(power[loudest] @ POOL + 1e-8)
    bands -= bands.mean(1, keepdims=True)
    cepstra = dct(bands, type=2, norm="ortho", axis=-1)[:, 1:17]
    spectral = np.concatenate((bands, cepstra), axis=1)
    summary = np.concatenate((spectral.mean(0), spectral.std(0)))
    centered = power[loudest].copy()
    centered[:, :3] = 0
    correlation = irfft(centered, axis=1)
    correlation /= correlation[:, :1] + 1e-8
    lags = np.arange(32, 214)
    values = correlation[:, lags]
    peaks = (values > correlation[:, lags - 1]) & (values >= correlation[:, lags + 1])
    best = (np.where(peaks, values, -1) - lags * 0.0008).argmax(1)
    reliability = values[np.arange(len(best)), best]
    voiced = np.argsort(reliability)[-max(1, len(best) // 2) :]
    pitch = np.log2(RATE / lags[best[voiced]])
    return np.concatenate(
        (
            summary,
            np.percentile(pitch, [10, 25, 50, 75, 90]),
            [pitch.std(), reliability.mean(), reliability.std()],
        )
    )


WIDTH = 5 * 512 + 104
ECHO_SHA = "b5b5aaf0d4278e76b04237b96605c603a2547cb53c79638b97e572f202104559"
ENCODER_SHA = "e0db705e94ec35d803b1df4f40cda23d064e1142977c80ab288430b109777a9d"


class Classifier:
    def __init__(self, parameters):
        self.parameters = {}
        for name, shape in (
            ("center", (WIDTH,)),
            ("scale", (WIDTH,)),
            ("weight", (WIDTH, 4)),
            ("bias", (4,)),
        ):
            value = parameters[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Unexpected age weights")
            self.parameters[name] = value
        if (self.parameters["scale"] <= 0).any():
            raise ValueError("Invalid normalization")

    def scores(self, vector):
        p = self.parameters
        if vector.shape[-1] != WIDTH or not np.isfinite(vector).all():
            raise ValueError("Unexpected age input")
        return (
            np.clip((vector - p["center"]) / p["scale"], -5, 5) @ p["weight"]
            + p["bias"]
        )

    def predict(self, vector):
        if vector.ndim != 1:
            raise ValueError("Expected a single voice vector")
        return GROUPS[int(self.scores(vector).argmax())].split("/")[1]


class VoiceAge:
    def __init__(self, models, weights):
        self.extractor = Extractor(models)
        with np.load(weights, allow_pickle=False) as params:
            self.classifier = Classifier(params)

    def __call__(self, x):
        return self.classifier.predict(self.extractor(x))
