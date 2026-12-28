"""Local speech recognition and synthesis. Model loading is explicit."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime.engine import SpeechEngine
    from .synthesis import SpeechSynthesizer

__all__ = ["SpeechEngine", "SpeechSynthesizer"]


def __getattr__(name: str):
    if name == "SpeechEngine":
        from .runtime.engine import SpeechEngine

        return SpeechEngine
    if name == "SpeechSynthesizer":
        from .synthesis import SpeechSynthesizer

        return SpeechSynthesizer
    raise AttributeError(name)
