import re

from .ctc import stops, words


def language(text):
    if re.search("[^а-яёa-z0-9' .,!?…:;’—–-]", text.casefold()):
        return None
    ru = len(re.findall("[а-яё]", text.casefold()))
    en = len(re.findall("[a-z]", text.casefold()))
    if ru and not en:
        return "ru"
    if en and not ru:
        return "en"
    return None


def accept(text):
    if not stops(text) and len(words(text)) >= 2:
        return language(text)
    return None
