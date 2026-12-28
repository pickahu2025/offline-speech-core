from __future__ import annotations

import re

LEXICON = {
    "ru": (
        (r"Тебе на,", "Тебе, на"),
        (r"Город на,", "Город, на"),
        (r"\[\[ʒˈɛ!\]\]", "[[ʒˈɛ]]"),
        (r"на \[\[pˈoɭkʲɪ.\]\]", "на по́лки"),
        (r"\[\[pʲˈermʲ,\]\]", "Пермь,"),
        (r"стоит, на Волге", "стои́т на Во́лге"),
        (r"\[\[xˈm, xˈm,\]\]", "[[xmː]], [[xmː]]"),
        (r"Спичлаб", "[[tʃˈɑtʲi]]"),
    ),
    "en": (
        (r"dollars, and", "dollars. And"),
        (r"five \[\[pˌiːˈɛm.\]\]", "five, P M"),
    ),
}


def articulate(text, lang):
    for pattern, pronunciation in LEXICON[lang]:
        text = re.sub(pattern, pronunciation, text, flags=re.IGNORECASE)
    return text


CADENCE = {
    "cadence": {
        "ru": [
            ("на, \\[\\[(kˈɑ|ˈɛn\\.|ʒˈɛ!)\\]\\]", "[[nə \\1]]"),
            ("Тебе \\[\\[", "Тебе, [["),
            ("на \\[\\[pˈoɭkʲɪ.\\]\\]", "[[nə pˈoɭkʲɪ.]]"),
            ("\\[\\[pʲˈermʲ,\\]\\]", "Пермь."),
            ("стоит, на Волге", "стоит на Волге"),
            ("\\[\\[xˈm, xˈm,\\]\\]", "Хм, хм, "),
            ("Спичлаб", "[[tʃˈɑtʲɪ]]"),
        ],
        "en": [
            ("dollars, and", "dollars. And"),
            ("\\[\\[pˌiːˈɛm.\\]\\]", "[[pˈiː ˈɛm.]]"),
            ("Don't worry,", "Don't worry!"),
        ],
    },
    "cadence2": {
        "ru": [
            ("на, \\[\\[(kˈɑ|ˈɛn\\.|ʒˈɛ!)\\]\\]", "на [[\\1]]"),
            ("Тебе на", "Тебе, на"),
            ("на \\[\\[pˈoɭkʲɪ.\\]\\]", "на полки"),
            ("\\[\\[pʲˈermʲ,\\]\\]", "Пермь,"),
            ("стоит, на Волге", "стоит на [[vˈoɭɡʲɪ.]]"),
            ("\\[\\[xˈm, xˈm,\\]\\]", "[[xm, xm,]] "),
            ("Спичлаб", "Ча́тти"),
        ],
        "en": [
            ("dollars, and", "dollars; and"),
            ("\\[\\[pˌiːˈɛm.\\]\\]", "P.M."),
            ("Don't worry,", "Don't worry."),
        ],
    },
}


def cadence(text, lang, variant):
    for pattern, pronunciation in CADENCE[variant][lang]:
        text = re.sub(pattern, pronunciation, text, flags=re.IGNORECASE)
    return text


def classroom(text, lang):
    if lang == "en":
        text = re.sub(r"\bdollars, and\b", "dollars. And", text)
        return re.sub(r"\[\[pˌiːˈɛm\.\]\]", "P M", text)
    text = re.sub(
        r"\bна,\s*\[\[(kˈɑ|ˈɛn|ʒˈɛ)([.!]?)\]\]",
        lambda m: "[[nə " + m[1] + "]]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bна \[\[pˈoɭkʲɪ\.\]\]", "[[nə pˈoɫkʲɪ]]", text)
    text = re.sub(
        r"\b(любимые|крупные|разные|другие) города\b",
        r"\1 [[ɡərʌdˈɑ]]",
        text,
        flags=re.IGNORECASE,
    )
    text = text.replace("[[pʲˈermʲ,]]", "Пермь,").replace(
        "стоит, на Волге", "стои́т на Во́лге"
    )
    text = text.replace("[[xˈm, xˈm,]]", "[[xmː]], [[xmː]]")
    return text
