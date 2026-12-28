from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from speechlab.core.common import RATE
from speechlab.detection.evidence import Evidence
from speechlab.recognition.bilingual import BilingualRecognizer as Bilingual
from speechlab.recognition.commands import Intent
from speechlab.recognition.preview import direct_command
from speechlab.recognition.routing import command_text, confirmed_command, route


@pytest.mark.parametrize("command", ["stop", "стоп", "стой"])
def test_russian_stop_is_not_rewritten_by_a_command_class(command):
    en = Mock(side_effect=AssertionError("Unnecessary English recognition"))
    assert route("стоп", -0.02, 0.02, command, 0.96, 0.01, 1, en) == (
        "стоп",
        "ru",
        "final_asr",
    )
    en.assert_not_called()


@pytest.mark.parametrize(
    ("hypothesis", "expected"),
    [
        ("Please stop.", ("Please stop.", "en")),
        ("Stop!", ("Stop!", "en")),
        ("shop", ("стоп", "ru")),
        ("stopwatch", ("стоп", "ru")),
        ("", ("стоп", "ru")),
    ],
)
def test_language_switch_requires_matching_english_asr(hypothesis, expected):
    actual = route("стоп", -0.1, 0.91, "stop", 0.99, 0.75, 1, lambda: hypothesis)
    assert actual[:2] == expected


def test_event_matching_has_no_effect_on_other_commands():
    assert confirmed_command("стоп", 0.4, 1.0, ["stop"])
    assert confirmed_command("stop", 0.4, 1.0, ["стоп"])
    assert not confirmed_command("stop", 0.4, 1.0, ["стой"])
    assert command_text("stop", 0.02, 0.01) == ("стоп", "ru")
    assert command_text("stop", 0.98, 0.99) == ("stop", "en")
    assert command_text("хватит", 0.98, 0.99) == ("хватит", "ru")
    assert direct_command("стоп", 0.999, 1.0, ["stop"])
    assert direct_command("stop", 0.999, 1.0, ["стоп"])
    assert not direct_command("last stop", 0.999, 1.0, ["stop"])
    assert not direct_command("стой", 0.999, 1.0, ["stop"])


def test_one_interrupt_per_turn_keeps_first_form_and_timestamp():
    e = Evidence()
    events = []
    hits = e.observe(0.5, "stop", ["стоп"], True)
    e.accept(hits, "joint", 0.6, events.append)
    e.accept(["stop", "стой"], "final_asr", 1.0, events.append)
    assert e.accepted == {"стоп": 0.6, "стой": 1.0}
    assert len(events) == 1
    assert events[0]["words"] == ["стоп"]
    assert e.at == 0.6


def test_phrase_keeps_transcript_and_emits_distinct_event():
    engine = Bilingual.__new__(Bilingual)
    engine.router = SimpleNamespace(intent=None)
    prediction = ("скажи время", -0.12, 0.02, "stop", 0.96)
    result = engine.verified(np.zeros(RATE), 0.01, {"stop": 0.4}, prediction)
    assert result == ("скажи время", "ru")
    assert engine.decision["event_words"] == ["стоп"]
    assert engine.decision["source"] == "joint_command"
    normal = (*prediction[:3], "other", 0.97)
    engine.verified(np.zeros(RATE), 0.01, {}, normal)
    assert "event_words" not in engine.decision


def test_preview_does_not_overwrite_phrase_after_event():
    engine = Bilingual.__new__(Bilingual)
    engine.preview_mode = "cascade"
    engine.prefix = Mock()
    engine.preview = Mock()
    engine.preview.predict.return_value = ("да", 0.9, 0.01, 0.0, 0.0)
    engine.preview_counts = Counter()
    engine.router = Mock(
        intent=Intent("stop", 0.97), short_vote=None, adapter=None, frame_en=None
    )
    engine.router.predict.return_value = ("скажи время", -0.1, 0.05, "stop", 0.96)
    assert engine.guided(np.zeros(RATE), 0.05, {}) == ("скажи время", "ru")
    assert engine.decision["event_words"] == ["стоп"]
