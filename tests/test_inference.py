import os
import tempfile
import unittest
from pathlib import Path

from speechcore.recognition.local import LocalRecognizer
from speechcore.roundtrip import PROMPTS
from speechcore.synthesis import SpeechSynthesizer


@unittest.skipUnless(os.getenv("SPEECHCORE_INTEGRATION") == "1", "Requires local ASR and TTS models")
class SpeechIntegrationTests(unittest.TestCase):
    def test_two_languages(self):
        tts = SpeechSynthesizer()
        asr = LocalRecognizer()
        with tempfile.TemporaryDirectory() as folder:
            for lang in ("ru", "en"):
                with self.subTest(lang=lang):
                    path = Path(folder) / f"{lang}.wav"
                    report = tts.say(PROMPTS[lang][0], lang, path)
                    self.assertGreater(report["seconds"], 0)
                    result = asr.transcribe(path)
                    self.assertTrue(result["text"])
                    self.assertEqual(len(result["candidates"]), 2)
                    self.assertTrue(next(h["text"] for h in result["candidates"] if h["language"] == lang))
