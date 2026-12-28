from __future__ import annotations

import re

import numpy as np
from scipy.signal import resample_poly

from .common import HOP, RATE

_SMALL = {
    "ru": "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split(),
    "en": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
}
_TENS = {
    "ru": "_ _ двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
    "en": "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split(),
}
_ORDINAL = "_ первый второй третий четвёртый пятый шестой седьмой восьмой девятый десятый одиннадцатый двенадцатый тринадцатый четырнадцатый пятнадцатый шестнадцатый семнадцатый восемнадцатый девятнадцатый двадцатый".split()
_LETTERS = dict(
    zip(
        "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
        "а бэ вэ гэ дэ е ё жэ зэ и и-краткое ка эль эм эн о пэ эр эс тэ у эф ха цэ че ша ща твёрдый-знак ы мягкий-знак э ю я".split(),
        strict=True,
    )
)
_SPELL = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "ˈeɪ bˈiː sˈiː dˈiː ˈiː ˈɛf dʒˈiː ˈeɪtʃ ˈaɪ dʒˈeɪ kˈeɪ ˈɛl ˈɛm ˈɛn ˈoʊ pˈiː kjˈuː ˈɑːɹ ˈɛs tˈiː jˈuː vˈiː dˈʌbəljˌuː ˈɛks wˈaɪ zˈiː".split(),
        strict=True,
    )
)
_LOANS = {
    "speechlab": "Ча́тти",
    "ok": "окей",
    "present": "Прэ́зент",
    "simple": "Си́мпл",
    "english": "И́нглиш",
    "future": "Фью́чер",
    "past": "Паст",
    "perfect": "Пё́рфект",
}
_STRESS = {
    "каталог": "kʌtʌɭˈok",
    "сшито": "sʃˈytʌ",
    "пермь": "pʲˈermʲ",
    "ёж": "jˈɵʃ",
    "хм": "xmː",
}
_MONTHS = (
    "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
)


def cardinal(n: int, lang: str, feminine: bool = False) -> str:
    if not 0 <= n < 100:
        raise ValueError("Expected 0..99")
    if n < 20:
        if lang == "ru" and feminine and n in (1, 2):
            return "одна" if n == 1 else "две"
        return _SMALL[lang][n]
    tens, units = divmod(n, 10)
    return _TENS[lang][tens] + (" " + cardinal(units, lang, feminine) if units else "")


def ordinal(n: int, date: bool = False) -> str:
    if not 1 <= n <= 31:
        raise ValueError("Expected 1..31")
    if n > 20 and n % 10:
        return cardinal(n // 10 * 10, "ru") + " " + ordinal(n % 10, date)
    word = _ORDINAL[n] if n <= 20 else "тридцатый"
    if date:
        return "третьего" if n == 3 else word[:-2] + "ого"
    return word


def decimal(m):
    integer, fraction = int(m[1]), int(m[2])
    whole = "целая" if integer % 10 == 1 and integer != 11 else "целых"
    tenths = "десятая" if fraction == 1 else "десятых"
    return f"{cardinal(integer, 'ru', True)} {whole} {cardinal(fraction, 'ru', True)} {tenths}"


def numbers(text, lang):
    def clock(m):
        h, minutes = int(m[1]), int(m[2])
        hour = cardinal(h, lang)
        if minutes == 0:
            return hour + (" ровно" if lang == "ru" else " o'clock")
        prefix = (" ноль" if lang == "ru" else " oh") if minutes < 10 else ""
        return hour + prefix + " " + cardinal(minutes, lang)

    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", clock, text)
    if lang == "ru":
        text = re.sub(r"\b(\d{1,2})[,.](\d)\b", decimal, text)
        text = re.sub(
            rf"\b([12]\d|3[01]|0?[1-9])(?=\s+(?:{_MONTHS})\b)",
            lambda m: ordinal(int(m[1]), True),
            text,
            flags=re.I,
        )
        text = re.sub(r"\b([12]\d|3[01]|[1-9])-й\b", lambda m: ordinal(int(m[1])), text)
    else:
        text = re.sub(r"\b([AP])M\b", r"\1 M", text)
    return re.sub(
        r"(?<![\w.,:])(\d{1,2})\b(?![.,:]\d|-\w)",
        lambda m: cardinal(int(m[1]), lang),
        text,
    )


def pronounce(match, lang):
    word = match[0].lower()
    before = match.string[max(0, match.start() - 96) : match.start()].lower()
    after = match.string[match.end() : match.end() + 96].lower()
    left = re.split(r"[.?!;,:]", before)[-1].strip()
    ctx = left + " " + re.split(r"[.?!;,:]", after)[0]
    ipa = None
    if lang == "ru":
        ipa = _STRESS.get(word)
        if word == "замок":
            ipa = (
                "zamˈok"
                if re.search(
                    r"\b(двер|ключ|навесн|запир|запер|закры|откры|багаж|кодовый|взлом|калит)",
                    ctx,
                )
                else "zˈɑmʌk"
            )
        elif word in ("атлас", "атласа"):
            cloth = re.search(
                r"\b(ткан|шит|сшит|плать|шёлк|рубаш|сарафан|юбк|лента|блуз)", ctx
            )
            ipa = ("ʌtɭˈɑs" if cloth else "ˈɑtɭʌs") + (
                "ʌ" if word.endswith("а") else ""
            )
        elif word == "мука":
            ipa = (
                "mˈukʌ"
                if re.search(
                    r"\b(страда|боль|ужас|настоящ|сущая|пытк|невыносим|душевн)", ctx
                )
                else "mʊkˈɑ"
            )
        elif word == "кружки" and re.search(
            r"\b(полк|чай|кофе|посуд|чаш|полож|стол|мо[ею]|вод)", ctx
        ):
            ipa = "krˈuʃkʲɪ"
        elif word == "полки" and re.search(
            r"\b(шкаф|книг|кухн|стен|посуд|полож|постав)", ctx
        ):
            ipa = "pˈoɭkʲɪ"
        elif word == "города" and re.search(r"\b[а-яё]+(?:ые|ие)$", left):
            ipa = "ɡərʌdˈɑ"
        elif word == "стоит" and re.match(r"\s+(на|в|около|у|перед|под)\b", after):
            ipa = "stʌˈit"
        elif word in _LOANS:
            return _LOANS[word]
    else:
        verb = re.search(
            r"\b(please|to|will|can|could|must|should|let's|did|you|we|they|i)$", left
        )
        if word == "record":
            ipa = "ɹɪkˈɔːɹd" if verb or not left else "ɹˈɛkɚd"
        elif word == "wind":
            ipa = "wˈaɪnd" if verb else "wˈɪnd"
        elif word == "read":
            past = re.search(r"\b(yesterday|ago|last|have|has|had)\b", ctx)
            ipa = (
                "ɹˈɛd"
                if past and not re.search(r"\b(will|to|did|can|could|shall)$", left)
                else "ɹˈiːd"
            )
    return f"[[{ipa}]]" if ipa else match[0]


def normalize(text: str, lang: str) -> str:
    if lang not in _SMALL:
        raise ValueError(f"Unknown language: {lang}")
    text = numbers(" ".join(text.replace("’", "'").split()), lang)
    if lang == "ru":
        text = re.sub(r"\bт\.\s*е\.", "то есть", text, flags=re.I)
        text = re.sub(r"\bт\.\s*к\.", "так как", text, flags=re.I)
        text = re.sub(
            r'[«“"]([а-яё])[»”"]',
            lambda m: _LETTERS[m[1].upper()].replace("-", " "),
            text,
            flags=re.I,
        )
        text = re.sub(r"\bхм-(?=хм\b)", "хм, ", text, flags=re.I)
    else:
        text = re.sub(
            r"\b[A-Z](?:,\s*[A-Z]){2,}\b",
            lambda m: "[[" + ", ".join(_SPELL[c] for c in m[0] if c in _SPELL) + "]]",
            text,
        )
    text = re.sub(r'[«»“”"]', "", text)
    text = re.sub(r"\s*[—–]\s*", ", ", text)
    text = re.sub(r",\s*,", ",", text)
    return re.sub(r"\b[a-zA-Zа-яА-ЯёЁ]+\b", lambda m: pronounce(m, lang), text)


def clauses(normalized):
    for part in re.split(
        r"(?<=[.!?;:])\s+|(?<=,)\s+(?![^\[]*\]\])(?=[^,]{14,}$)", normalized
    ):
        if part.strip():
            yield re.sub(r"\]\]([,!.?;:])", r"\1]]", part.strip())


def trim_prefix(pcm):
    reserve = RATE * 40 // 1000
    prefix = pcm[: RATE // 2]
    active = np.flatnonzero(np.abs(prefix.astype(np.int32)) > 16)
    if not active.size:
        return pcm
    return pcm[max(0, int(active[0]) - reserve) :]


def stream(voice, text, lang, *, trim=False):
    from piper_tts import SynthesisConfig

    normalized = normalize(text, lang)
    pause = 0
    for part in clauses(normalized):
        if pause:
            yield np.zeros(pause, dtype="<i2")
        speed = 1.07 if lang == "ru" else 1.03
        if len(part) < 18:
            speed *= 1.12
        if "!" in part:
            speed *= 0.96
        if re.search(r"\b(медленнее|slower)\b", part, flags=re.I):
            speed *= 1.12
        config = SynthesisConfig(
            length_scale=speed, noise_scale=0.36, noise_w_scale=0.20, volume=0.91
        )
        for packet in voice.synthesize(part, syn_config=config):
            pcm = resample_poly(packet.audio_float_array, RATE, packet.sample_rate)
            pcm = np.clip(pcm * 32767, -32768, 32767).astype("<i2")
            if trim and pcm.size:
                pcm = trim_prefix(pcm)
                trim = False
            for pos in range(0, len(pcm), HOP):
                yield pcm[pos : pos + HOP]
        pause = 1920 if part.rstrip("]")[-1:] in ".!?" else 1040
