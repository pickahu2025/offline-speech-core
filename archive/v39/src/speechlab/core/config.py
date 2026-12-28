from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import get_type_hints


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ApplicationConfig:
    profile: str = "default"
    model_dir: str = "../models"
    offline: bool = True


@dataclass(frozen=True, slots=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 6
    frame_ms: int = 20
    sample_format: str = "int16"


@dataclass(frozen=True, slots=True)
class ResourcesConfig:
    asr_cpu_cores: int = 2
    asr_memory_mb: int = 2000
    tts_cpu_cores: int = 2
    tts_memory_mb: int = 1000


@dataclass(frozen=True, slots=True)
class FrontendConfig:
    quantized: bool = False
    residual_echo: bool = False
    nearfield: bool = False
    cleanup: str = "off"
    focus: str = "off"
    rescue: str = "off"
    enhancement: str = "off"
    scene: str = "both"
    duplex_mode: str = "array"
    sentence_echo: bool = True
    playback_guard: bool = True
    adaptive: bool = False


@dataclass(frozen=True, slots=True)
class RecognitionConfig:
    fast_route: bool = False
    profile: str = "balanced"
    russian_mode: str = "boost"
    english_context: str = "guarded"
    preview_mode: str = "cascade"
    short_language: bool = True
    recovery: str = "supported"
    prefill: str = "guarded"


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    endpoint_ms: int = 280
    timing: str = "fixed"
    release_policy: str = "guarded"
    sensitive: bool = True
    aligned: bool = True
    context_mode: str = "ambient"
    opening_mode: str = "dual"
    hold: bool = True
    trim_pause: bool = True
    pace: bool = True
    carry: bool = True
    brief_carry: bool = True


@dataclass(frozen=True, slots=True)
class CommandsConfig:
    early_check: bool = False
    pulse: bool = False
    consensus_pulse: bool = False
    interrupt_mode: str = "isolated"
    experimental_detector: bool = False


@dataclass(frozen=True, slots=True)
class AddressingConfig:
    enabled: bool = True
    presence_mode: str = "density"


@dataclass(frozen=True, slots=True)
class SynthesisConfig:
    engine: str = "piper"
    profile: str = "precise_trim"
    russian_voice: str = "ru_RU-denis-medium"
    english_voice: str = "en_US-ljspeech-medium"


@dataclass(frozen=True, slots=True)
class ExperimentsConfig:
    ctc_rescoring: bool = False
    language_probe: bool = False
    english_second_pass: bool = False


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    enabled: bool = True
    save_events: bool = False
    save_audio: bool = False


@dataclass(frozen=True, slots=True)
class Config:
    models: Path
    application: ApplicationConfig
    audio: AudioConfig
    resources: ResourcesConfig
    frontend: FrontendConfig
    recognition: RecognitionConfig
    segmentation: SegmentationConfig
    commands: CommandsConfig
    addressing: AddressingConfig
    synthesis: SynthesisConfig
    experiments: ExperimentsConfig
    telemetry: TelemetryConfig


def validate_config(config: Config) -> None:
    seg = config.segmentation
    if seg.aligned and not seg.sensitive:
        raise ConfigurationError("aligned requires sensitive")
    if seg.brief_carry and not seg.carry:
        raise ConfigurationError("brief_carry requires carry")
    if seg.carry and not (
        seg.hold and seg.trim_pause and seg.pace and seg.context_mode == "ambient"
    ):
        raise ConfigurationError(
            "carry requires paired context, hold, pace and trim_pause"
        )
    if seg.endpoint_ms % 20 or not 120 <= seg.endpoint_ms <= 600:
        raise ConfigurationError("endpoint_ms must be 120..600 in steps of 20")
    if not config.application.model_dir.strip():
        raise ConfigurationError("Empty model directory")
    r = config.resources
    if not (
        1 <= r.asr_cpu_cores <= 2
        and 1 <= r.tts_cpu_cores <= 2
        and 1 <= r.asr_memory_mb <= 2000
        and 1 <= r.tts_memory_mb <= 1000
    ):
        raise ConfigurationError("Resource limits outside the device budget")
    variable = {
        "application": {"model_dir"},
        "segmentation": {
            "endpoint_ms",
            "brief_carry",
            "carry",
            "pace",
            "hold",
            "trim_pause",
        },
        "telemetry": {"save_events", "enabled"},
    }
    for key in get_type_hints(Config):
        if key in ("models", "resources"):
            continue
        obj = getattr(config, key)
        for field in fields(obj):
            if (
                field.name not in variable.get(key, set())
                and getattr(obj, field.name) != field.default
            ):
                raise ConfigurationError(
                    f"Unsupported {key}.{field.name} in the default engine"
                )


def load_config(path: str | Path = "configs/default.toml") -> Config:
    file = Path(path).resolve()
    with file.open("rb") as source:
        data = tomllib.load(source)
    sections = get_type_hints(Config)
    del sections["models"]
    if set(data) != set(sections):
        raise ConfigurationError(
            f"Missing or unknown sections {sorted(set(sections) ^ set(data))}"
        )
    parts = {}
    for name, cls in sections.items():
        raw = data[name]
        schema = get_type_hints(cls)
        if not isinstance(raw, dict) or set(schema) != set(raw):
            raise ConfigurationError(f"Missing or unknown {name} fields")
        for k, expected in schema.items():
            if type(raw[k]) is not expected:
                raise ConfigurationError(
                    f"Invalid {name}.{k}, expected {expected.__name__}"
                )
        parts[name] = cls(**raw)
    config = Config(
        models=(file.parent / parts["application"].model_dir).resolve(), **parts
    )
    validate_config(config)
    return config
