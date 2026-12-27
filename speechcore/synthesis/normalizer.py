"""General text preparation independent of a particular prompt list."""

import re
import unicodedata


def normalize(text: str, lang: str) -> str:
    if lang not in ("ru", "en"):
        raise ValueError("Expected ru or en")
    if not isinstance(text, str) or "\x00" in text:
        raise ValueError("Expected plain text")
    text = " ".join(unicodedata.normalize("NFC", text).split())
    text = re.sub(r"\s+[—–]\s+", ", ", text)
    text = text.translate(str.maketrans("", "", '«»“”"'))
    if lang == "ru":
        text = re.sub(r"\bт\.\s*е\.", "то есть", text, flags=re.I)
    if not any(c.isalnum() for c in text):
        raise ValueError("No words or numbers to speak")
    return text


def clauses(text: str):
    for clause in re.split(r"(?<=[.!?;])\s+|(?<=,)\s+(?=[^,]{15,}$)", text):
        yield from re.split(r"(?<=:)\s+|(?<=,)\s+(?=and\b)", clause)
