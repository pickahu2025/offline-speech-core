"""Cancellable clause synthesis and safe output publishing."""

import os
import tempfile
import wave
from pathlib import Path
from threading import Event, Lock

import numpy as np

from .audio_trim import HOP, RATE, trim_prefix
from .normalizer import clauses, normalize
from .piper import Piper, parameters


class SynthesisCancelled(RuntimeError):
    pass


class SpeechSynthesizer:
    def __init__(self, root=Path("models")):
        self.root = Path(root)
        self._guard = Lock()
        self._cancel = Event()

    def cancel(self):
        self._cancel.set()

    def _checkpoint(self):
        if self._cancel.is_set():
            raise SynthesisCancelled("Speech request cancelled")

    def stream(self, text, lang):
        normalized = normalize(text, lang)
        if not self._guard.acquire(blocking=False):
            raise RuntimeError("Another speech request is active")
        try:
            self._cancel.clear()
            voice = Piper(self.root, lang)
            options = parameters(normalized, lang)
            pause = 0
            for clause in clauses(normalized):
                self._checkpoint()
                pcm = voice.render(clause, options, self._checkpoint)
                if pause:
                    pcm = np.pad(pcm, (pause, 0))
                else:
                    pcm = trim_prefix(pcm)
                for pos in range(0, len(pcm), HOP):
                    self._checkpoint()
                    yield pcm[pos:pos + HOP]
                pause = 1920 if clause.endswith((".", "!", "?")) else 720
            self._checkpoint()
        finally:
            self._guard.release()

    def say(self, text, lang, output):
        output = Path(output)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            staging = Path(folder) / "speech.wav"
            with wave.open(str(staging), "wb") as dest:
                dest.setparams((1, 2, RATE, 0, "NONE", ""))
                for block in self.stream(text, lang):
                    dest.writeframesraw(block.tobytes())
                samples = dest.getnframes()
                if not samples:
                    raise ValueError("No synthesized samples")
            os.link(staging, output)
        return {"language": lang, "file": str(output), "seconds": samples / RATE}
