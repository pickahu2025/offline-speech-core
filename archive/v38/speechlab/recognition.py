from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .common import RATE
from .offline import session

NEMO = "sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k-int8"
ZIPFORMER = "sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16"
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
    def __init__(self, path, threads=2):
        self.model = session(path, threads)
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
        ids = out.argmax(-1)
        keep = (ids != len(ALPHABET)) & np.r_[True, ids[1:] != ids[:-1]]
        text = "".join(ALPHABET[t] for t in ids[keep]).strip()
        score = float(out.max(-1)[keep].mean()) if np.any(keep) else -100
        return text, score

    def __call__(self, audio):
        return self.decode(self.infer(audio)[0][0])


class Recognizer:
    def __init__(self, models: Path):
        self.russian = RussianCTC(models / "v3_ctc.int8.onnx")
        import sherpa_onnx as sherpa

        self.online = sherpa.OnlineRecognizer.from_transducer(
            tokens=str(models / ZIPFORMER / "tokens.txt"),
            encoder=str(models / ZIPFORMER / "encoder.int8.onnx"),
            decoder=str(models / ZIPFORMER / "decoder.onnx"),
            joiner=str(models / ZIPFORMER / "joiner.int8.onnx"),
            num_threads=1,
            enable_endpoint_detection=False,
        )
        self.multi = sherpa.OfflineRecognizer.from_nemo_ctc(
            model=str(models / NEMO / "model.int8.onnx"),
            tokens=str(models / NEMO / "tokens.txt"),
            num_threads=2,
        )
        self.reset()

    def reset(self):
        self.stream = self.online.create_stream()

    def push(self, audio):
        self.stream.accept_waveform(RATE, audio)
        updated = False
        while self.online.is_ready(self.stream):
            self.online.decode_stream(self.stream)
            updated = True
        return self.online.get_result(self.stream).strip() if updated else None

    def finish(self, audio):
        ru, score = self.russian(audio)
        self.reset()
        if ru in ("кхватит", "хватить"):
            ru = "хватит"
        if ru and score > -0.085 and len(ru) > 5 and not stops(ru):
            return ru, "ru"
        stream = self.multi.create_stream()
        stream.accept_waveform(RATE, audio)
        self.multi.decode_stream(stream)
        multi = stream.result.text.strip()
        latin = len(re.findall("[A-Za-z]", multi))
        cyr = len(re.findall("[А-Яа-яёЁ]", multi))
        if stops(ru) and not stops(multi):
            return ru, "ru"
        if stops(multi) and not stops(ru):
            return multi, "en" if "stop" in words(multi) else "ru"
        if latin > cyr and (latin >= 3 or not ru or score < -0.12):
            return multi, "en"
        if ru:
            return ru, "ru"
        return (multi, "en" if latin > cyr else "ru") if words(multi) else ("", "none")
