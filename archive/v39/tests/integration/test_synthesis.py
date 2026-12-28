from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf

from speechlab.models import ModelRegistry

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
@pytest.mark.models
@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("ru", "В окне загорелся зелёный маяк."),
        ("en", "The green beacon is on."),
    ],
)
def test_local_piper_cli(tmp_path: Path, lang: str, text: str) -> None:
    registry = ModelRegistry(ROOT / "models")
    if not all(
        registry.location(key).is_file() for key in registry.required_models("tts")
    ):
        pytest.skip("Local Piper voices not prepared")
    output = tmp_path / f"{lang}.wav"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "speechlab",
            "say",
            "--lang",
            lang,
            "--text",
            text,
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert isinstance(report, dict)
    info = sf.info(output)
    assert info.format == "WAV" and info.channels == 1 and info.subtype == "PCM_16"
    signal, rate = sf.read(output, dtype="int16")
    assert rate == 16000 and signal.size and abs(signal.astype("i")).max() > 100
