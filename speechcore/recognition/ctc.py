"""Bind the shared CTC frontend to the optional research encoder."""

from ..ctc import ALPHABET, STOP, RussianCTC as BaseCTC, stops, words
from .runtime import session

ZIPFORMER = "sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16"
__all__ = ["ALPHABET", "STOP", "ZIPFORMER", "RussianCTC", "stops", "words"]


class RussianCTC(BaseCTC):
    def __init__(self, path, threads=2):
        super().__init__(session(path, threads))
