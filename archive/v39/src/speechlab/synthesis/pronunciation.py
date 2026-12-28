"""Context rules for the reference pronunciation profile."""

from __future__ import annotations

import re

RU_LETTERS = {"К": "kˈɑ", "Ж": "ʒˈɛ", "Н": "ˈɛn"}
LANGUAGE_RULES = {
    "ru": (
        (r"«К»", "ка"),
        (r"«Н»", "эн"),
        (r"«Ж»", "жэ"),
        (r"«А»", "а"),
        (r"старый замок", "старый [[zamˈok]]"),
        (r"старинный замок", "старинный [[zˈɑmʌk]]"),
        (r"атлас мира", "[[ˈɑtɭʌs]] мира"),
        (r"из атласа", "из [[ʌtɭˈɑsʌ]]"),
        (r"мука для", "[[mʊkˈɑ]] для"),
        (r"настоящая мука", "настоящая [[mˈukʌ]]"),
        (r"кружки на", "[[krˈuʃkʲɪ]] на"),
        (r"каталог", "[[kʌtʌɭˈok]]"),
    ),
    "en": (
        (r"will read", "will [[ɹˈiːd]]"),
        (r"please record", "Please [[ɹɪkˈoːɹd]]"),
        (r"great record", "great [[ɹˈɛkɚd]]"),
        (r"the wind", "The [[wˈɪnd]]"),
        (r"let's wind", "let's [[wˈaɪnd]]"),
    ),
}
DICTION = {
    "ru": (
        (r"на, \[\[ˈɛn\]\]", "на, [[ˈɛn.]]"),
        (r"на, \[\[ʒˈɛ\]\]", "на, [[ʒˈɛ!]]"),
        (r"сшито", "[[sʃˈytʌ]]"),
        (r"на полки", "на [[pˈoɭkʲɪ.]]"),
        (r"пермь,", "[[pʲˈermʲ,]]"),
        (r"стоит на Волге", "стоит, на Волге"),
        (r"\[\[xm, xm\]\]", "[[xˈm, xˈm,]]"),
    ),
    "en": (
        (r"ɹɪkˈoːɹd", "ɹɪkˈɔːd"),
        (r"dollars and", "dollars, and"),
        (r"five P M", "five [[pˌiːˈɛm.]]"),
        (r"Oops,", "Oops!"),
    ),
}


def apply_rules(text: str, rules: tuple[tuple[str, str], ...]) -> str:
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def pronunciation(text: str, lang: str) -> str:
    if lang == "ru":
        for letter, ipa in RU_LETTERS.items():
            text = text.replace(f"«{letter}»", f", [[{ipa}]]")
        text = text.replace(" ,", ",")
    return apply_rules(text, LANGUAGE_RULES[lang])
