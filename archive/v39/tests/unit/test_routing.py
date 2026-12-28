from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from speechlab.core.common import RATE
from speechlab.recognition.bilingual import BilingualRecognizer as Bilingual
from speechlab.recognition.bilingual import fast_choice


def engine(english=0.95, partial="", prediction=None):
    recognizer = object.__new__(Bilingual)
    recognizer.preview_mode = "cascade"
    recognizer.preview_counts = Counter()
    recognizer.ru_counts = Counter()
    recognizer.preview = Mock()
    recognizer.preview.predict.return_value = ("other", 0.99, english, 0.1, 0.1)
    recognizer.prefix = Mock()
    recognizer.partial = {"ru": partial}
    recognizer.router = SimpleNamespace(
        predict=Mock(return_value=prediction or ("шум", -0.5, 0.99, "other", 0.95))
    )
    recognizer.large = object()
    recognizer.english = Mock(return_value="small model")
    recognizer.decode_large = Mock(return_value="Good morning.")
    return recognizer


def run(asr, prior=0.98, acoustic=()):
    return asr.guided(np.zeros(2 * RATE, dtype="f"), prior, acoustic)


@pytest.mark.parametrize(
    ("enabled", "mode", "expected_calls"),
    [(False, "cascade", 2), (True, "cascade", 1), (True, "quick", 2)],
)
@pytest.mark.parametrize(
    ("answer", "expected"), [("stop", "stop"), ("", "small model")]
)
def test_retry_cache_only_in_accelerated_cascade(
    enabled, mode, expected_calls, answer, expected
):
    asr = engine()
    assert asr.fast_route is False
    asr.fast_route = enabled
    asr.preview_mode = mode
    asr.decode_large.return_value = answer
    assert run(asr) == (expected, "en")
    assert asr.decode_large.call_count == expected_calls
    assert asr.preview_counts["fast_large_reused"] == 2 - expected_calls
    assert asr.english.call_count == int(not answer)
    assert ("fast_plan" in asr.decision) == (expected_calls == 1)


def test_no_cross_turn_cache():
    asr = engine()
    asr.fast_route = True
    asr.decode_large.side_effect = ["stop", "Next turn"]
    assert run(asr) == ("stop", "en")
    assert run(asr) == ("Next turn", "en")
    assert asr.decode_large.call_count == 2
    assert asr.preview_counts["fast_large_reused"] == 1


def test_russian_stream_only_requests_verification():
    asr = engine(
        partial="скажи мне", prediction=("скажи мне время", -0.12, 0.15, "other", 0.9)
    )
    asr.fast_route = True
    assert run(asr, 0.1) == ("скажи мне время", "ru")
    asr.router.predict.assert_called_once()
    asr.decode_large.assert_not_called()
    asr.english.assert_not_called()
    assert asr.preview_counts["fast_check_ru"] == 1
    assert asr.preview_counts["fast_ru_redirect"] == 1
    assert asr.decision["fast_plan"] == "check_ru"


def test_rejected_russian_probe_reuses_prediction():
    asr = engine(partial="скажи мне")
    asr.fast_route = True
    asr.decode_large.return_value = ""
    assert run(asr, 0.2) == ("small model", "en")
    asr.router.predict.assert_called_once()
    asr.decode_large.assert_called_once()
    assert asr.preview_counts["fast_ru_redirect"] == 0


def test_unconfirmed_partial_stop_is_not_an_event():
    asr = engine(partial="стой")
    asr.fast_route = True
    assert run(asr) == ("Good morning.", "en")
    asr.router.predict.assert_called_once()
    assert asr.preview_counts["fast_check_stop"] == 1
    assert "event_words" not in asr.decision


def test_english_requires_two_words_for_new_shortcut():
    asr = engine(english=0.62)
    asr.fast_route = True
    asr.decode_large.side_effect = ["Good morning.", "Good"]
    assert run(asr) == ("Good morning.", "en")
    asr.router.predict.assert_not_called()
    assert run(asr) == ("Good", "en")
    asr.router.predict.assert_called_once()
    assert asr.preview_counts["fast_en_bypass"] == 1
    assert asr.preview_counts["fast_try_en"] == 2
    assert asr.preview_counts["fast_large_reused"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"seconds": 1.89},
        {"english": 0.54},
        {"prior": 0.84},
        {"acoustic": {"stop": 1.0}},
        {"partial": "стой"},
        {"partial": "два слова"},
        {"phrase": "then stop"},
        {"family": 0.5},
        {"binary": 0.5},
    ],
)
def test_ambiguous_input_cannot_add_an_english_shortcut(change):
    fields = {
        "direct": False,
        "seconds": 1.9,
        "english": 0.55,
        "prior": 0.85,
        "acoustic": (),
        "partial": "",
        "phrase": "other",
        "family": 0.2,
        "binary": 0.1,
    }
    assert fast_choice(**fields) == "try_en"
    assert fast_choice(**fields | change) == "default"


def test_existing_early_command_path_is_unchanged():
    asr = engine()
    asr.fast_route = True
    asr.preview.predict.return_value = ("да", 0.99, 0.01, 0.02, 0.05)
    assert asr.guided(np.zeros(RATE, dtype="f"), 0.01, ()) == ("да", "ru")
    asr.router.predict.assert_not_called()
    asr.decode_large.assert_not_called()
    assert asr.preview_counts == {"early_command": 1}
