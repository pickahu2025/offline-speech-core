"""Reproducible TTS-to-ASR integration check on original synthetic prompts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .alignment import alignment
from .ctc import words
from .recognition.local import LocalRecognizer
from .synthesis import SpeechSynthesizer

PROMPTS = {
    "ru": (
        "Добрый день, сегодня мы проверяем качество звука.",
        "На верхней полке лежит зелёный блокнот.",
        "Поставь кружку рядом с окном.",
        "Покажи ближайшую остановку автобуса.",
        "Где находится вход в музей?",
        "Сделай музыку немного тише.",
        "Стоп.",
        "Завтра утром мы поедем на электричке.",
    ),
    "en": (
        "The blue bicycle is waiting near the station.",
        "A small boat crossed the river.",
        "Move the lamp closer to the window.",
        "Which train leaves the platform first?",
        "We can finish the report after lunch.",
        "Could you turn the lights off?",
        "Stop.",
        "The silver key is on the desk.",
    ),
}


def tokens(text):
    return words(text.replace("ё", "е").replace("Ё", "Е"))


def run(root):
    tts = SpeechSynthesizer(root)
    asr = LocalRecognizer(root)
    rows = []
    with TemporaryDirectory() as tmp:
        for lang, prompts in PROMPTS.items():
            for i, prompt in enumerate(prompts):
                path = Path(tmp) / f"{lang}{i}.wav"
                tts.say(prompt, lang, path)
                result = asr.transcribe(path)
                reference = tokens(prompt)
                counts = alignment(reference, tokens(result["text"]))
                rows.append({
                    "language": lang,
                    "prompt": prompt,
                    "detected": result["language"],
                    "text": result["text"],
                    "errors": sum(counts),
                    "words": len(reference),
                })
    summary = {}
    for label in ("ru", "en", "all"):
        part = [r for r in rows if label == "all" or r["language"] == label]
        errors = sum(r["errors"] for r in part)
        total = sum(r["words"] for r in part)
        summary[label] = {
            "utterances": len(part),
            "language_correct": sum(r["language"] == r["detected"] for r in part),
            "exact": sum(r["errors"] == 0 for r in part),
            "errors": errors, "words": total, "wer": round(errors / total, 5),
        }
    return {"summary": summary, "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    print(json.dumps(run(parser.parse_args().models), ensure_ascii=False, indent=2))
