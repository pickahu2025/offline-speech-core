"""Create local Piper voices and control speaking rate."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from piper_tts import PiperVoice, SynthesisConfig

    from speechlab.core.config import Config


def load_voices(config: Config) -> dict[str, PiperVoice]:
    import onnxruntime as ort
    from piper_tts import PiperConfig, PiperVoice

    from speechlab.models import ModelRegistry

    registry = ModelRegistry(config.models)
    registry.verify("tts")
    settings = config.synthesis
    names = {"ru": settings.russian_voice, "en": settings.english_voice}
    ort.set_seed(41)
    voices = {}
    for lang, name in names.items():
        key = f"voice_{lang}"
        if registry.location(key).name != f"{name}.onnx":
            raise ValueError(f"Unexpected voice for {lang}")
        path = registry.resolve(f"{key}_config")
        parameters = PiperConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
        engine = registry.load_onnx(key, threads=config.resources.tts_cpu_cores)
        voices[lang] = PiperVoice(session=engine, config=parameters)
    return voices


def parameters(text: str, lang: str, normalized: str) -> SynthesisConfig:
    from piper_tts import SynthesisConfig

    speed = 1.13 if "медленнее" in text.lower() else (0.96 if "!" in text else 1.0)
    if lang == "ru":
        speed *= 1.13 if len(text) < 20 else 1.04
    if "[[" in normalized or ":" in normalized:
        speed *= 1.06
    return SynthesisConfig(
        length_scale=speed, noise_scale=0.42, noise_w_scale=0.25, volume=0.91
    )
