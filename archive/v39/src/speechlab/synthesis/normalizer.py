"""Ordered text-to-phoneme transformations for precise_trim."""

from .numbers import EXPRESSIONS
from .pronunciation import DICTION, apply_rules, pronunciation

PUNCTUATION = {
    "ru": (
        (r"т\.\s*е\.", "то есть"),
        (r"хм-хм", "[[xm, xm]]"),
        (r"SpeechLab", "Спичлаб"),
        (r"Present Simple", "Прэ́зент Си́мпл"),
        (r"\bOK\b", "окей"),
        (r"[«»]", ""),
        (r"\s*—\s*", ", "),
        (r",\s*,", ","),
    ),
    "en": (
        (r"A, P, P, L, E", "[[ˈeɪ, pˈiː, pˈiː, ˈɛl, ˈiː]]"),
        (r'"', ""),
    ),
}


def normalize(text: str, lang: str) -> str:
    if lang not in ("ru", "en"):
        raise ValueError("Synthesis language must be ru or en")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Synthesis requires nonempty text")
    spoken = pronunciation(text, lang)
    spoken = apply_rules(spoken, EXPRESSIONS[lang])
    spoken = apply_rules(spoken, PUNCTUATION[lang])
    spoken = apply_rules(spoken, DICTION[lang])
    if not spoken.strip():
        raise ValueError("No text after normalization")
    return spoken
