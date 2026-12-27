from __future__ import annotations

from speechcore.recognition.evidence import key, matches
from speechcore.recognition.ctc import stops, words
from speechcore.recognition.router import KWS


def command_language(command):
    return "en" if command in {"yes", "no", "stop"} else "ru"


def english_probability(p_en, prior):
    return 0.85 * p_en + 0.15 * prior


def command_text(command, p_en, prior):
    if key(command) == "stop":
        return (
            ("stop", "en")
            if english_probability(p_en, prior) >= 0.25 or prior >= 0.5
            else ("стоп", "ru")
        )
    return command, command_language(command)


def preserve_phrase(decision, original, candidate):
    text, _ = original
    replacement, _ = candidate
    if original != candidate and len(words(text)) > 1 and not stops(text):
        hits = stops(replacement)
        if hits and len(words(replacement)) == 1:
            decision["event_words"] = hits
            return original
    return candidate


def route(ru, confidence, p_en, command, probability, prior, seconds, english):
    english_vote = english_probability(p_en, prior)
    if ru in ("кхватит", "хватить"):
        ru = "хватит"
    if stops(ru):
        if (
            ru == "стоп"
            and key(command) == "stop"
            and probability >= 0.9
            and english_vote >= 0.5
        ):
            en = english()
            if "stop" in stops(en):
                return en, "en", "command_asr"
        return ru, "ru", "final_asr"
    if ru in {"да", "нет"} and english_vote < 0.5:
        return ru, "ru", "final_asr"
    if (
        command in {"да", "нет", "yes", "no"}
        and probability >= 0.80
        and 0.45 <= seconds <= 1.65
        and len(words(ru)) <= 2
    ):
        return command, command_language(command), "command"
    if ru and (
        english_vote < 0.45
        or (confidence > -0.07 and len(ru) > 6 and english_vote < 0.7)
    ):
        text, lang = ru, "ru"
    else:
        en = english()
        if stops(en):
            return en, "en", "final_asr"
        if words(en) and (english_vote >= 0.5 or not ru or confidence < -0.13):
            text, lang = en, "en"
        else:
            text, lang = ru, "ru"
    if not words(text):
        return "", "none", "empty"
    return text, lang, "final_asr"


def confirmed_command(command, probability, seconds, acoustic):
    return (
        key(command) in KWS
        and 0.45 <= seconds <= 2.1
        and (
            probability >= 0.75 or (probability >= 0.35 and matches(command, acoustic))
        )
    )
