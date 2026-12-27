"""Parallel language hypotheses for one offline utterance."""

import json
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..assets import verify
from ..common import RATE
from .ctc import stops


def pcm_blocks(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getsampwidth(), source.getnchannels()) != (RATE, 2, 1):
            raise ValueError("Expected mono PCM16 WAV at 16 kHz. Run clean on an array recording first.")
        total = source.getnframes()
        if not total:
            raise ValueError("Empty recording")
        for offset in range(0, total, 1600):
            size = min(1600, total - offset)
            raw = source.readframes(size)
            if len(raw) != size * 2:
                raise ValueError("Truncated WAV data")
            yield raw


@dataclass(frozen=True)
class Hypothesis:
    language: str
    text: str
    score: float


def hypothesis(language, results, duration):
    text = " ".join(r["text"].strip() for r in results if r.get("text"))
    tokens = [w for result in results for w in result.get("result", [])]
    span = sum(max(0, w["end"] - w["start"]) for w in tokens)
    quality = sum(w["conf"] * max(0, w["end"] - w["start"]) for w in tokens)
    coverage = min(1.0, span / duration) if duration > 0 else 0.0
    score = quality / span * coverage ** 0.5 if span else 0.0
    return Hypothesis(language, text, round(score, 6))


def choose(candidates):
    available = [h for h in candidates if h.text]
    best = max(available, key=lambda h: h.score, default=Hypothesis("none", "", 0))
    return {"language": best.language, "text": best.text, "keywords": stops(best.text),
            "candidates": [asdict(h) for h in candidates]}


class LocalRecognizer:
    def __init__(self, root=Path("models"), lang="auto"):
        if lang not in ("auto", "ru", "en"):
            raise ValueError("Language must be ru, en or auto")
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except ImportError as error:
            raise RuntimeError("Install vosk from requirements-speech.txt") from error
        SetLogLevel(-1)
        self.decoder = KaldiRecognizer
        languages = ("ru", "en") if lang == "auto" else (lang,)
        self.models = {k: Model(str(verify(Path(root), f"asr_{k}"))) for k in languages}

    def transcribe(self, path):
        streams = {k: self.decoder(model, RATE) for k, model in self.models.items()}
        for stream in streams.values():
            stream.SetWords(True)
        results = {k: [] for k in streams}
        samples = 0
        for raw in pcm_blocks(path):
            samples += len(raw) // 2
            for lang, stream in streams.items():
                if stream.AcceptWaveform(raw):
                    results[lang].append(json.loads(stream.Result()))
        choices = []
        for lang, stream in streams.items():
            results[lang].append(json.loads(stream.FinalResult()))
            choices.append(hypothesis(lang, results[lang], samples / RATE))
        return choose(choices)


def research_transcript(root, path):
    from .factory import build_recognizer

    recognizer = build_recognizer(root)
    chunks = []
    for raw in pcm_blocks(path):
        block = np.frombuffer(raw, dtype="<i2").astype("f") / 32768
        recognizer.push(block)
        chunks.append(block)
    recognizer.push(np.empty(0, dtype="f"), finish=True)
    text, lang = recognizer.finish(np.concatenate(chunks))
    return {"language": lang, "text": text, "keywords": stops(text)}
