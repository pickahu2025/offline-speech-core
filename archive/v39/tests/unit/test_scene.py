from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import softmax

from speechlab.core.common import RATE
from speechlab.frontend.scene import Beam
from speechlab.recognition.bilingual import BilingualRecognizer as Bilingual


def direct(near, noise, levels, frames):
    n = near.shape[-1]
    eps = 0.0001 * (near + noise).trace(axis1=1, axis2=2).real + 1e-09
    x = frames.T.astype(np.complex128)
    target = near[:, :, :4].mean(2)
    rhs = np.stack((x.conj(), target), axis=-1)
    scores, estimates = ([], [])
    for scale in levels:
        total = near + scale * (noise + eps[:, None, None] * np.eye(n))
        solution = np.linalg.solve(total, rhs)
        power, estimate = (x[:, None, :] @ solution)[:, 0, :].T
        scores.append(-np.linalg.slogdet(total)[1] - n * np.log(power.real + 1e-06))
        estimates.append(estimate)
    smooth = np.stack(
        [
            np.convolve(np.pad(s, 1, mode="edge"), [1, 2, 1], mode="valid")
            for s in scores
        ]
    )
    return (softmax(smooth / 6, axis=0) * estimates).sum(axis=0)


@pytest.mark.parametrize(
    ("channels", "scales"),
    [(8, [0.001, 0.1, 1, 10, 100]), (13, [0.15, 2, 20, 200, 2000])],
)
def test_generalized_eigen_filter_matches_direct_complex_solve(channels, scales):
    rng = np.random.default_rng(channels)

    def sample(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    def covariance():
        observations = sample((11, channels + 2, channels))
        return observations.conj().transpose(0, 2, 1) @ observations

    near, noise = (covariance(), covariance())
    frames = sample((channels, 11)).astype("F")
    frames[:, 5] = 0
    beam = Beam(near, noise, scales)
    actual = beam.apply(frames)
    np.testing.assert_allclose(
        actual, direct(near, noise, scales, frames), rtol=3e-05, atol=2e-06
    )
    assert np.isfinite(actual).all() and actual[5] == 0


def multilingual():
    engine = object.__new__(Bilingual)
    engine.multilingual = True
    engine.multi_direct = True
    engine.online = {}
    engine.preview = Mock()
    engine.preview.predict.return_value = ("other", 0.9, 0.99, 0.0, 0.0)
    engine.preview_mode = "cascade"
    engine.preview_counts = Counter()
    engine.english = Mock(return_value="small model")
    engine.router = SimpleNamespace(
        predict=Mock(return_value=("шум", -0.5, 0.99, "other", 0.95))
    )
    engine.large = Mock()
    engine.large_calls = 0
    engine.reset()
    return engine


def test_multilingual_direct_then_english_then_verified_only_decode_once():
    engine = multilingual()
    engine.large.create_stream.return_value.result.text = "  stop  "
    audio = np.zeros(2 * RATE, "f")
    engine.raw_transcript = Mock(wraps=engine.raw_transcript)
    assert engine.finish(audio) == ("stop", "en")
    assert engine.raw_transcript.call_count == 3
    assert all((c.args[0] is audio for c in engine.raw_transcript.call_args_list))
    assert engine.large_calls == 1
    engine.large.create_stream.assert_called_once()
    engine.large.decode_stream.assert_called_once()
    engine.router.predict.assert_called_once()
    assert engine.multi_cache is None
    engine.large.create_stream.return_value.result.text = "добрый вечер"
    assert engine.finish(audio) == ("добрый вечер", "ru")
    assert engine.large_calls == 2


def test_multilingual_cache_is_scoped_to_the_actual_audio():
    engine = multilingual()
    audio = np.zeros(RATE, "f")
    stream = engine.large.create_stream.return_value
    stream.result.text = "доброе утро"
    assert engine.raw_transcript(audio) == "доброе утро"
    assert engine.decode_large(audio) == ""
    stream.result.text = "good morning"
    assert engine.decode_large(audio.copy()) == "good morning"
    assert engine.large_calls == 2
