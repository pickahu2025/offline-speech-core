"""One command line for the offline speech components."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

from speechlab.core.config import Config, load_config
from speechlab.models import ModelError, ModelRegistry


def arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="speechlab")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "transcribe", "stream", "say"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=Path("configs/default.toml"), type=Path)
        p.add_argument("--debug", action="store_true")
        if name == "doctor":
            p.add_argument(
                "--profile", choices=("asr", "tts", "default", "dev"), default="default"
            )
        elif name == "say":
            p.add_argument("--lang", choices=("ru", "en"), required=True)
            p.add_argument("--text", required=True)
            p.add_argument("--output", type=Path, required=True)
        elif name == "transcribe":
            p.add_argument("--input", type=Path, required=True)
            p.add_argument("--output", type=Path)
            p.add_argument("--events", action="store_true")
        else:
            p.add_argument("--input", choices=("stdin", "microphone"), default="stdin")
            p.add_argument("--format", choices=("pcm16",), default="pcm16")
            p.add_argument("--device", type=int)
    return parser.parse_args(argv)


def output(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def doctor(config: Config, profile: str) -> None:
    from speechlab.runtime.offline import isolate

    isolate()
    missing = [
        k
        for k in (
            "numpy",
            "scipy",
            "soundfile",
            "onnxruntime",
            "sherpa_onnx",
            "piper_tts",
            "kaldi_native_fbank",
        )
        if importlib.util.find_spec(k) is None
    ]
    if missing:
        raise RuntimeError(
            f"Missing packages {', '.join(missing)}. Install the project first."
        )
    registry = ModelRegistry(config.models)
    registry.verify(profile)
    output(
        {
            "status": "ok",
            "machine": platform.machine(),
            "python": platform.python_version(),
            "profile": profile,
            "offline": True,
            "logical_cpus": len(os.sched_getaffinity(0)),
            "models_verified": len(registry.required_models(profile)),
        }
    )


def execute(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.command == "doctor":
        return doctor(config, args.profile)
    if args.command == "say":
        from speechlab.synthesis import SpeechSynthesizer

        output(SpeechSynthesizer(config).say(args.text, args.lang, args.output))
        return
    from speechlab.runtime.engine import SpeechEngine

    if args.command == "transcribe":
        if not args.input.is_file():
            raise FileNotFoundError(args.input)
        if args.output and args.output.exists():
            raise FileExistsError(args.output)
    engine = SpeechEngine(config)
    if args.command == "stream":
        from speechlab.audio import MicrophoneSource, PcmSource

        source = (
            PcmSource(sys.stdin.buffer)
            if args.input == "stdin"
            else MicrophoneSource(args.device)
        )
        with engine.new_session(realtime=True) as session:
            for event in session.process(source):
                output(event.as_dict())
        return
    from speechlab.core.common import PREDICTIONS, save_json, write_rows

    turns = engine.process(args.input)
    result = engine.row(args.input.stem, turns)
    if args.output:
        args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
        write_rows(args.output / "predictions.csv", PREDICTIONS, [result])
        if config.telemetry.enabled:
            save_json(args.output / "performance.json", engine.stats())
        if args.events or config.telemetry.save_events:
            save_json(args.output / "events.json", {"segments": engine.pipe.trace})
    output(result)


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    try:
        execute(args)
        return 0
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError, ValueError, ImportError, MemoryError) as exc:
        if args.debug:
            raise
        print(f"speechlab: {exc}", file=sys.stderr)
        if isinstance(exc, ModelError):
            print(
                "Run python scripts/prepare_models.py --profile default",
                file=sys.stderr,
            )
        return 2
