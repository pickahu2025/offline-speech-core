"""Use a separate locally installed speech program over stdin/stdout."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..assets import verify
from .audio_trim import convert


def parameters(text, lang):
    speed = 1.13 if "медленнее" in text.lower() else (0.96 if "!" in text else 1.0)
    if lang == "ru":
        speed *= 1.13 if len(text) < 20 else 1.04
    if ":" in text:
        speed *= 1.06
    return ["--length-scale", str(speed), "--noise-scale", "0.42",
            "--noise-w-scale", "0.25", "--volume", "0.91"]


class Piper:
    def __init__(self, root, lang):
        executable = "piper.exe" if os.name == "nt" else "piper"
        local = Path(sys.executable).with_name(executable)
        program = str(local) if local.is_file() else shutil.which(executable)
        if not program:
            raise RuntimeError("Install Piper CLI from requirements-speech.txt")
        model = verify(root, f"tts_{lang}")
        config = verify(root, f"tts_{lang}_config")
        self.rate = json.loads(config.read_text(encoding="utf-8"))["audio"]["sample_rate"]
        self.args = [program, "-m", str(model.resolve()), "-c", str(config.resolve()), "--output-raw"]

    def render(self, text, options, cancel):
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        with subprocess.Popen(self.args + options, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, env=env) as proc:
            payload = (text + "\n").encode("utf-8")
            try:
                while True:
                    cancel()
                    try:
                        audio, stderr = proc.communicate(payload, timeout=0.15)
                        break
                    except subprocess.TimeoutExpired:
                        payload = None
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
        if proc.returncode:
            raise RuntimeError(stderr.decode("utf-8", "replace")[-500:])
        if not audio or len(audio) % 2:
            raise ValueError("Invalid PCM output from Piper")
        samples = np.frombuffer(audio, dtype="<i2").astype("f") / 32768
        return convert(samples, self.rate)
