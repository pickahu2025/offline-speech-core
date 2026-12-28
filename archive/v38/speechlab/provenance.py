from __future__ import annotations

import json
from pathlib import Path

from .common import save_json
from .listening import audio_id
from .router import digest


def binding(out: Path, keys):
    return {
        "audio": {k: audio_id(out, k) for k in keys},
        "transcripts": digest(out / "tts_asr.csv"),
    }


def bind_transcripts(out, keys):
    save_json(out / "tts_checksums.json", binding(out, keys))


def verify_transcripts(out, keys):
    path = out / "tts_checksums.json"
    expected = json.loads(path.read_text(encoding="utf-8"))
    if binding(out, keys) != expected:
        raise ValueError("TTS audio or transcript changed. Re-run Whisper on this set.")
