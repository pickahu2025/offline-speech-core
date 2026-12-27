from __future__ import annotations

import re

import numpy as np

STOP = frozenset(("стоп", "хватит", "стой", "stop"))
ALPHABET = " абвгдежзийклмнопрстуфхцчшщъыьэюя"


def words(text):
    return re.findall(r"[a-zа-яё0-9']+", text.lower())


def stops(text):
    return list(dict.fromkeys(w for w in words(text) if w in STOP))


def mel_filters():
    hz = 700 * (np.geomspace(1, 1 + 8000 / 700, 66) - 1)
    freq = np.linspace(0, 8000, 161)
    slopes = freq[None, :] - hz[:, None]
    delta = np.diff(hz)[:, None]
    return np.maximum(
        0, np.minimum(slopes[:-2] / delta[:-1], -slopes[2:] / delta[1:])
    ).astype("f")


class RussianCTC:
    def __init__(self, model):
        self.model = model
        self.filters = mel_filters()
        self.window = np.hanning(321)[:-1].astype("f")

    def infer(self, audio):
        frames = np.lib.stride_tricks.sliding_window_view(audio, 320)[::160]
        power = np.abs(np.fft.rfft(frames * self.window)) ** 2
        mel = np.log(np.maximum(self.filters @ power.T, 1e-9)).astype("f")
        return self.model.run(
            None,
            {
                "features": mel[None],
                "feature_lengths": np.array([mel.shape[1]], dtype=np.int64),
            },
        )

    @staticmethod
    def decode(out):
        out = np.asarray(out)
        if out.ndim != 2 or out.shape[1] != len(ALPHABET) + 1 or not np.isfinite(out).all():
            raise ValueError("Expected finite frame scores with a final blank column")
        if len(out) == 0:
            return "", -100
        ids = out.argmax(-1)
        keep = (ids != len(ALPHABET)) & np.r_[True, ids[1:] != ids[:-1]]
        text = "".join(ALPHABET[t] for t in ids[keep]).strip()
        score = float(out.max(-1)[keep].mean()) if np.any(keep) else -100
        return text, score

    def __call__(self, audio):
        return self.decode(self.infer(audio)[0][0])
