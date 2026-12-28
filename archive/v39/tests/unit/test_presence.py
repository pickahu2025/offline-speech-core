from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from speechlab.detection.presence import Presence, classify, evidence, verify

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/silero_vad.onnx"


@pytest.fixture(scope="module")
def model():
    return Presence(MODEL)


@pytest.mark.parametrize("size", [1, 511, 512, 513, 1536, 16000])
def test_detector_frames(model, size):
    y = model.probabilities(np.zeros(size, "f"))
    assert y.shape == (1, (size + 511) // 512)
    peak, voiced = evidence(y[0])
    assert peak < 0.5 and voiced == 0


def test_independent_states(model):
    rng = np.random.default_rng(42)
    audio = rng.normal(size=(2, 7000)).astype("f") * 0.02
    saved = audio.copy()
    together = model.probabilities(audio)
    for i, x in enumerate(audio):
        np.testing.assert_allclose(together[i], model.probabilities(x)[0], atol=2e-06)
    np.testing.assert_array_equal(model.probabilities(audio), together)
    np.testing.assert_array_equal(audio, saved)


@pytest.mark.parametrize(
    "samples",
    [[], [float("inf")], [float("nan")], np.zeros((2, 0)), np.zeros((2, 1, 1))],
)
def test_invalid_audio(model, samples):
    with pytest.raises(ValueError):
        model.probabilities(samples)


@pytest.mark.parametrize("values", [[], [1.1], [-1], [float("nan")], [[0.4, 0.5]]])
def test_invalid_vad(values):
    with pytest.raises(ValueError):
        evidence(values)


def test_model_guard(tmp_path):
    p = tmp_path / "silero_vad.onnx"
    p.write_bytes(b"other")
    with pytest.raises(ValueError, match="Unexpected"):
        Presence(p)


@pytest.mark.parametrize(
    "text,accepted",
    [
        ("", False),
        ("СТОП!", False),
        ("да хватит", False),
        ("please stop", False),
        ("ещё", True),
    ],
)
def test_stop_exempt(text, accepted):
    fake = Mock()
    assert verify(fake, "density", None, text, "ru", {}, 0.0, accepted) == (
        text,
        "ru",
        {"action": "bypass"},
    )
    fake.probabilities.assert_not_called()


def test_no_language_switch():
    fake = Mock()
    fake.probabilities.return_value = np.array([[0.91, 0.73]])
    route = {"source": "adapted_ctc", "base_ru": "ты тут"}
    assert (
        verify(fake, "density", None, "you there", "en", route, 0.9, False)[0]
        == "you there"
    )
    assert (
        verify(fake, "density", None, "ты уже тут", "ru", route, 0.9, False)[0]
        == "ты тут"
    )
    route["base_ru"] = "стой"
    assert (
        verify(fake, "density", None, "ты уже тут", "ru", route, 0.9, False)[0]
        == "ты уже тут"
    )
    assert evidence([0.2, 0.5, 0.5, 1.0]) == (1.0, 3)


def test_density():
    assert classify(0.8, 11, 0.95, -0.2, 2, 1, "density") == "restore"
    assert classify(0.8, 12, 0.95, -0.2, 2, 1, "density") == "keep"
    assert classify(0.8, 11, 0.95, -0.2, 2, 0, "density") == "keep"
    assert classify(0.45, 0, 0.92, -0.2, 2, 0, "density") == "keep"
    assert classify(0.45, 0, 0.88, -0.2, 2, 0, "density") == "suppress"
    assert classify(0.95, 12, 0.5, -0.51, 2, 1, "density") == "suppress"
    assert classify(0.95, 12, 0.5, -0.51, 2, 1, "soft") == "keep"
    with pytest.raises(ValueError):
        classify(0.8, 10, 0.5, -0.5, 2, 0, "bogus")
