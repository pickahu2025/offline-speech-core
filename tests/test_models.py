import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from speechcore import vad
from speechcore.__main__ import experiment
from speechcore.delay import align
from speechcore.train_delay import evaluate
from speechcore.delay import parameters


class AlignmentTests(unittest.TestCase):
    def test_alignment_before_suppression(self):
        for delay in (0, 20, 30, 80, 100):
            with self.subTest(delay=delay):
                result = experiment(seed=710, delay_ms=delay, auto_align=True)
                self.assertEqual(result["alignment"]["lag_samples"], 16 * delay)
                self.assertGreater(result["echo_only_reduction_db"], 14)

    def test_short_or_silent(self):
        for ref in (np.ones(400), np.zeros(16000)):
            signal, outcome = align(ref, ref)
            self.assertIs(signal, ref)
            self.assertEqual(outcome["shift_samples"], 0)

    def test_unrelated_sources(self):
        rng = np.random.default_rng(117)
        _, outcome = align(rng.normal(size=16000), rng.normal(size=16000))
        self.assertEqual(outcome["shift_samples"], 0)

    def test_separate_validation_seed(self):
        results = evaluate(parameters(), seed=904)
        self.assertGreaterEqual(results["accepted_usable"], 175)
        self.assertLessEqual(results["accepted_unusable"], 10)


class VoiceTests(unittest.TestCase):
    @patch("speechcore.vad.urllib.request.urlopen")
    def test_download_rejects_corruption(self, request):
        request.return_value = io.BytesIO(b"truncated")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            with self.assertRaises(ValueError):
                vad.fetch(path)
            self.assertFalse(path.exists())

    @patch("speechcore.vad.urllib.request.urlopen")
    def test_existing_file_preserved(self, request):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            path.write_bytes(b"user file")
            with self.assertRaises(ValueError):
                vad.fetch(path)
            request.assert_not_called()
            self.assertEqual(path.read_bytes(), b"user file")

    def test_frame_context_and_padding(self):
        data = io.BytesIO()
        with wave.open(data, "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(np.ones(531, dtype="<i2").tobytes())
        data.seek(0)
        model = Mock()
        model.run.return_value = (np.array([[0.2]]), np.ones((2, 1, 128), "f"))
        with wave.open(data, "rb") as src:
            rows = list(vad.probabilities(src, model))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["end_s"], 531 / 16000)
        inputs = model.run.call_args.args[1]
        self.assertEqual(inputs["input"].shape, (1, 576))
        self.assertEqual(inputs["sr"].shape, ())
        self.assertEqual(np.count_nonzero(inputs["input"]), 64 + 19)
        self.assertTrue(inputs["state"].all())
