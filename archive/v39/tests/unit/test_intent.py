from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from speechlab.core.common import RATE
from speechlab.recognition.bilingual import BilingualRecognizer as Bilingual
from speechlab.recognition.commands import Intent, IntentHead, describe
from speechlab.recognition.english import FILES, use_large, verify

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("seconds", "confidence", "prior", "expected"),
    [
        (1.6, 0.9, 0.4, True),
        (1.59, 1, 1, False),
        (2, 0.89, 0.8, False),
        (2, 1, 0.39, False),
    ],
)
def test_english_route(seconds, confidence, prior, expected):
    assert use_large(seconds, confidence, prior) is expected


@pytest.mark.parametrize(
    ("ru", "small", "large", "expected", "calls"),
    [
        ("", "stop", "slow", "stop", 0),
        ("и", "", "noise", "", 0),
        ("и", "hello", "...", "hello", 1),
        ("длинная", "hello", "", "hello", 1),
        ("длинная", "lost", "Found!", "Found!", 1),
    ],
)
def test_fallback(ru, small, large, expected, calls):
    engine = Bilingual.__new__(Bilingual)
    engine.english = Mock(return_value=small)
    engine.large = Mock()
    engine.large_calls = 0
    engine.large.create_stream.return_value.result.text = large
    audio = np.zeros(2 * RATE, dtype=np.float32)
    assert engine.sentence(audio, 0.95, 0.95, ru) == expected
    assert engine.large_calls == engine.large.decode_stream.call_count == calls
    assert engine.english.call_count <= 1


@pytest.mark.parametrize(
    ("phrase", "probability", "previous", "acoustic", "expected"),
    [
        ("other", 1, "noise", [], False),
        ("да", 1, "", [], False),
        ("нет", 1, "no", [], False),
        ("london", 1, "I am alone", [], False),
        ("да", 0.9, "так", [], True),
        ("да", 0.65, "так", [], False),
        ("нет", 1, "стой", [], False),
        ("stop", 1, "last stop", [], False),
        ("stop", 0.66, "shop", ["stop"], True),
        ("stop", 0.66, "shop", [], False),
        ("stop", 0.94, "shop", [], True),
        ("стой", 1, "stop", [], False),
    ],
)
def test_command_constraints(phrase, probability, previous, acoustic, expected):
    assert Intent(phrase, probability).accept(previous, acoustic) == expected


def test_intent_embedding():
    head = IntentHead(ROOT / "models/intents.npz")
    assert len(head.labels) == 16
    mid = np.ones((1, 4, 768), dtype="f")
    logits = np.zeros((1, 4, 34), dtype="f")
    frames = (logits, mid, mid)
    x = describe(frames)
    assert x.shape == (4642,)
    np.testing.assert_allclose(x[-1536:], 0, atol=1e-06)
    choice = head(frames)
    assert choice.phrase in head.labels and 0 < choice.confidence <= 1


def test_corrupt_command_scale(tmp_path):
    with np.load(ROOT / "models/intents.npz", allow_pickle=False) as src:
        contents = dict(src)
    contents["scale"][2] = 0
    bad = tmp_path / "bad.npz"
    np.savez(bad, **contents)
    with pytest.raises(ValueError, match="scale"):
        IntentHead(bad)


def test_invalid_archive_contents(tmp_path):
    with pytest.raises(ValueError, match="Parakeet"):
        verify(tmp_path)
    path = tmp_path / next(iter(FILES))
    path.write_bytes(b"bad model")
    with pytest.raises(ValueError, match="Parakeet"):
        verify(tmp_path)
