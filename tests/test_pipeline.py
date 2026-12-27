import io
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from speechcore.__main__ import experiment, process_file
from speechcore.alignment import alignment
from speechcore.beam import Beam
from speechcore.boundary import TurnState, endpoint
from speechcore.common import HOP, RATE, SEC
from speechcore.constants import TAPS
from speechcore.context import descriptors, features
from speechcore.ctc import ALPHABET, RussianCTC
from speechcore.duplex import descriptor
from speechcore.echo import PriorEcho, ResidualEcho
from speechcore.features import BANDS, BINS, SpatialFilter
from speechcore.loopback import suppress_overlap
from speechcore.residual import suppress
from speechcore.segment import Segmenter
from speechcore.source import PcmSource, WavSource
from speechcore.spatial import suppress as spatial_suppress


class InputTests(unittest.TestCase):
    def test_partial_block(self):
        data = np.ones((HOP + 3, 6), dtype="<i2")
        first, last = PcmSource(io.BytesIO(data.tobytes()))
        self.assertEqual(first.valid_samples, HOP)
        self.assertEqual(last.timestamp, SEC)
        self.assertEqual(last.valid_samples, 3)
        self.assertFalse(last.samples[3:].any())

    def test_truncated_pcm(self):
        with self.assertRaises(ValueError):
            list(PcmSource(io.BytesIO(bytes(13))))

    def test_wave_round_trip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "in.wav"
            destination = path.with_name("out.wav")
            data = np.zeros((HOP * 21 + 19, 6), dtype="<i2")
            data[:, 0] = np.arange(len(data))
            with wave.open(str(path), "wb") as stream:
                stream.setparams((6, 2, RATE, 0, "NONE", ""))
                stream.writeframes(data.tobytes())
            process_file(path, destination, 1)
            with wave.open(str(destination)) as stream:
                self.assertEqual(stream.getnchannels(), 1)
                self.assertEqual(stream.readframes(len(data)), data[:, 0].tobytes())
            with self.assertRaises(FileExistsError):
                process_file(path, destination, 1)
            with self.assertRaises(ValueError):
                list(WavSource(destination))


class DspTests(unittest.TestCase):
    def test_demo_improves_aligned_echo(self):
        for seed in (1, 42, 103):
            scores = experiment(seed)
            self.assertGreater(scores["echo_only_reduction_db"], 12)
            self.assertGreater(scores["overlap_output_snr_db"], scores["overlap_input_snr_db"])

    def test_bypass(self):
        self.assertEqual(experiment(strength=0)["echo_only_reduction_db"], 0)
        x = np.arange(5, dtype="f")
        np.testing.assert_array_equal(suppress(x, x), x)

    def test_invalid_signals(self):
        for x, y in (([0], [0, 1]), ([np.nan], [0]), ([[0]], [[0]])):
            with self.assertRaises(ValueError):
                suppress(x, y)

    def test_stream_and_spatial_features(self):
        w = np.zeros((BINS, TAPS + 3), "F")
        processor = SpatialFilter(w)
        block = np.random.default_rng(0).normal(size=(HOP, 6)).astype("f")
        vector, residual = processor.analyse(block)
        manual = spatial_suppress(processor.spectra[0], processor.history, w)
        np.testing.assert_allclose(manual, residual)
        self.assertEqual(descriptor(vector, processor.spectra[0]).shape, (228,))
        out = processor.render(residual, np.ones(BANDS, "f"), 1)
        self.assertEqual(out.shape, (HOP,))
        self.assertTrue(np.isfinite(out).all())

    def test_no_reference(self):
        frame = np.ones(BINS, "F")
        for model in (PriorEcho(), ResidualEcho()):
            np.testing.assert_array_equal(model.filter(frame, frame * 0), frame)

    def test_covariance_beam(self):
        covariance = np.repeat(np.eye(4)[None], BINS, axis=0)
        beam = Beam(covariance, covariance, [0.5, 1, 2])
        out = beam.apply(np.zeros((4, BINS), "F"))
        self.assertEqual(out.shape, (BINS,))
        self.assertFalse(out.any())

    def test_context(self):
        frames = descriptors(np.zeros((50 * HOP, 5), "f"))
        self.assertEqual(features(frames, 21).shape, (280,))
        with self.assertRaises(ValueError):
            features(frames, 49)


class SequenceTests(unittest.TestCase):
    def test_endpoint(self):
        seg = Segmenter()
        turn = TurnState()
        for n, probability in enumerate([0.99] * 8 + [0.0] * 16, 1):
            seg.feed(np.zeros(HOP), probability, SEC * n)
            turn.update(probability, 0.8)
            if n == 2:
                self.assertFalse(seg.active)
            if n == 8:
                self.assertFalse(endpoint(seg, SEC * n, turn, "fixed"))
        self.assertEqual(endpoint(seg, SEC * n, turn, "fixed"), "pause")

    def test_repeated_tokens_and_blank(self):
        index = ALPHABET.index("ю")
        logits = np.eye(len(ALPHABET) + 1)[[index, index, len(ALPHABET), index]]
        self.assertEqual(RussianCTC.decode(logits)[0], "юю")
        self.assertEqual(RussianCTC.decode(logits[:0])[0], "")
        with self.assertRaises(ValueError):
            RussianCTC.decode(np.zeros((2, 8)))

    def test_loopback_preserves_interrupt(self):
        self.assertEqual(suppress_overlap("cobalt lantern stop", "cobalt lantern stop"), "stop")

    def test_edit_counts(self):
        self.assertEqual(alignment(["x", "y"], ["z"]), (1, 1, 0))
        self.assertEqual(alignment([], ["x"]), (0, 0, 1))
