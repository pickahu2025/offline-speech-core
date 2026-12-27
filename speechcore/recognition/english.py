from __future__ import annotations

from speechcore.recognition.router import digest

NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
ARCHIVE_SHA = "32138e576b4f074155bb3c51f3a7c242c741948b5fce2c6e670cfbf43ccd4775"
FILES = {
    "decoder.int8.onnx": "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41",
    "encoder.int8.onnx": "742e2e690c0e3c4196a7563c78152828e6c11a8c91f8c9152844ea8541355837",
    "joiner.int8.onnx": "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428",
    "encoder.int8.weights": "b6678f0e972a038eb45f0f891c3a6be4a810131570e1d4b4702112a7b5aacfbb",
    "tokens.txt": "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
}


def verify(folder):
    for file, expected in FILES.items():
        p = folder / file
        if not p.is_file() or p.is_symlink() or digest(p) != expected:
            raise ValueError(f"Missing or invalid Parakeet file: {p}")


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


def use_large(seconds, confidence, prior):
    return seconds >= 1.6 and confidence >= 0.90 and prior >= 0.40
