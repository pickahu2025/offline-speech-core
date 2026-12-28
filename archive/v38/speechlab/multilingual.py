from __future__ import annotations

import re

from .recognition import stops, words
from .router import digest

NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
ARCHIVE_SHA = "45894326b0394a80b928be7f80dad937e94275acd0ebbd8de356c95f4d539f9d"
FILES = {
    "decoder.int8.onnx": "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
    "encoder.int8.onnx": "d3b34b1c10a55f1346d8d7d9ab20e162ecda65dc128c3eb46cc80580d5e126ec",
    "encoder.int8.weights": "20ae5418d9d0a91e0ebe711d1c308dc01b63995aa7e46da42ab2b4e53106e98f",
    "joiner.int8.onnx": "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
    "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
}


def verify(folder):
    if len(FILES) != 5:
        raise ValueError("Incomplete manifest")
    for filename, expected in FILES.items():
        path = folder / filename
        if not path.is_file() or path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Unverified Parakeet v3 component {path}")


def recognizer(folder):
    import sherpa_onnx as sherpa

    verify(folder)
    return sherpa.OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        joiner=str(folder / "joiner.int8.onnx"),
        tokens=str(folder / "tokens.txt"),
        num_threads=2,
        feature_dim=128,
        model_type="nemo_transducer",
    )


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
