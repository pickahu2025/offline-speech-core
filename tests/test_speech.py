import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch
from contextlib import ExitStack

import numpy as np

from speechcore import assets
from speechcore.recognition.factory import build_recognizer
from speechcore.recognition.local import Hypothesis, choose, hypothesis, pcm_blocks
from speechcore.recognition.routing import preserve_phrase, route
from speechcore.synthesis import SpeechSynthesizer, SynthesisCancelled
from speechcore.synthesis.normalizer import clauses, normalize


class RecognitionTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(choose([Hypothesis("en", "", 0)])["language"], "none")

    def test_duration_weighted_score(self):
        result = hypothesis("ru", [{"text": "тест", "result": [
            {"start": 0, "end": 1, "conf": 0.8},
            {"start": 1, "end": 4, "conf": 0.4},
        ]}], 4)
        self.assertAlmostEqual(result.score, 0.5)

    def test_language_and_interrupt(self):
        result = choose([Hypothesis("en", "snow", 0.1), Hypothesis("ru", "стой", 0.9)])
        self.assertEqual((result["language"], result["keywords"]), ("ru", ["стой"]))

    def test_original_router(self):
        self.assertEqual(route("", -1, 0.9, "", 0, 1, 2, lambda: "hello")[1], "en")
        self.assertEqual(route("стоп", 0, 0.1, "", 0, 0, 1, lambda: "")[1], "ru")

    def test_preserve_full_phrase(self):
        event = {}
        full = ("please slow down", "en")
        self.assertEqual(preserve_phrase(event, full, ("stop", "en")), full)
        self.assertEqual(event["event_words"], ["stop"])

    def test_first_utterance_has_preview_stream(self):
        from speechcore.recognition import factory
        from speechcore.recognition.bilingual import BilingualRecognizer

        engine = BilingualRecognizer.__new__(BilingualRecognizer)
        engine.router = MagicMock()
        engine.online = {}
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            (root / "router.npz").touch()
            stack.enter_context(patch.object(factory, "BilingualRecognizer", return_value=engine))
            stack.enter_context(patch.object(factory.english, "recognizer"))
            for name in ("IntentHead", "LanguageHead", "ShortClassifier", "RussianAdapter",
                         "digest", "Preview"):
                stack.enter_context(patch.object(factory, name))
            recognizer = build_recognizer(root)
            block = np.zeros(1600, dtype="f")
            recognizer.push(block)
            recognizer.preview.encoder.stream.return_value.push.assert_called_once_with(block)

    def test_missing_weights(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            build_recognizer(Path(folder))

    def test_stereo_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.wav"
            with wave.open(str(path), "wb") as output:
                output.setparams((2, 2, 16000, 0, "NONE", ""))
                output.writeframes(bytes(400))
            with self.assertRaises(ValueError):
                list(pcm_blocks(path))


class SynthesisTests(unittest.TestCase):
    def test_prepare(self):
        self.assertEqual(normalize(" Привет    —  мир! ", "ru"), "Привет, мир!")
        self.assertEqual(list(clauses("First! Second?")), ["First!", "Second?"])
        with self.assertRaises(ValueError):
            normalize("   ", "en")

    @patch("speechcore.synthesis.engine.Piper")
    def test_cancellation_and_reuse(self, voice):
        voice.return_value.render.return_value = np.ones(900, dtype="<i2") * 120
        synth = SpeechSynthesizer()
        blocks = synth.stream("First", "en")
        self.assertEqual(len(next(blocks)), 320)
        with self.assertRaises(RuntimeError):
            next(synth.stream("Busy", "en"))
        synth.cancel()
        with self.assertRaises(SynthesisCancelled):
            next(blocks)
        self.assertEqual(sum(map(len, synth.stream("Again", "en"))), 900)

    @patch("speechcore.synthesis.engine.Piper")
    def test_preserve_destination_on_error(self, voice):
        voice.return_value.render.side_effect = RuntimeError("engine failure")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "test.wav"
            synth = SpeechSynthesizer()
            with self.assertRaises(RuntimeError):
                synth.say("Hello", "en", target)
            self.assertFalse(target.exists())
            target.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                synth.say("Hello", "en", target)
            self.assertEqual(target.read_bytes(), b"existing")


class AssetTests(unittest.TestCase):
    @patch("speechcore.assets.urllib.request.urlopen")
    def test_bad_download_not_installed(self, request):
        request.return_value = io.BytesIO(b"bad")
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            try:
                assets.fetch(Path(folder), "asr_ru")
            finally:
                self.assertFalse(list(Path(folder).iterdir()))

    @patch("speechcore.assets.urllib.request.urlopen")
    def test_existing_file_never_replaced(self, request):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / assets.MANIFEST["tts_en"]["name"]
            path.write_bytes(b"existing")
            with self.assertRaises(ValueError):
                assets.fetch(root, "tts_en")
            self.assertEqual(path.read_bytes(), b"existing")
            request.assert_not_called()
