from pathlib import Path

import numpy as np
import pytest

from speechlab.detection.evidence import Evidence
from speechlab.recognition.router import LABELS, summarize
from speechlab.recognition.routing import confirmed_command, route

MODELS = Path(__file__).resolve().parents[2] / "models"


def test_early_requires_both_sources():
    e = Evidence()
    assert not e.observe(0.1, "стоп", [], True)
    assert not e.observe(0.15, "", ["стой"], True)
    assert e.observe(0.3, "", ["stop"], True) == ["stop"]
    assert not e.observe(1.2, "", ["stop"], True)


def test_first_timestamp_never_overwritten():
    e = Evidence()
    events = []
    e.accept(["stop"], "joint", 0.6, events.append)
    e.accept(["стоп"], "final_asr", 0.95, events.append)
    assert e.trace()["source"] == "joint"
    assert len(events) == 1 and e.at == 0.6


def test_old_profile_accepts_neural():
    assert Evidence().observe(0.2, "стой", [], False) == ["стой"]


def test_reject_unconfirmed_short_command():
    assert not confirmed_command("stop", 0.6, 1.4, {"стой": 0.1})
    assert confirmed_command("stop", 0.6, 1.4, {"stop": 0.1})
    assert not confirmed_command("stop", 0.99, 4.0, {"stop": 0.1})
    assert not confirmed_command("other", 0.99, 0.9, {})


def test_encoder_output_checks():
    outputs = [np.zeros((1, 6, d), "f") for d in (34, 768, 768)]
    assert summarize(outputs).shape == (3106,)
    outputs[1][0, 1, 2] = np.nan
    with pytest.raises(ValueError):
        summarize(outputs)


def test_russian_does_not_invoke_english():

    def unexpected():
        raise AssertionError("English decoder called")

    assert route("идём домой", -0.2, 0.01, "other", 0.95, 0.75, 2.0, unexpected)[
        :2
    ] == ("идём домой", "ru")
    assert route("хватит", -0.1, 0.74, "other", 0.72, 0.8, 1.0, unexpected)[:2] == (
        "хватит",
        "ru",
    )


def test_english_sentences_kept():
    assert route("сто", -0.2, 0.92, "stop", 0.6, 0.2, 1.0, lambda: "Please stop.")[
        :2
    ] == ("Please stop.", "en")


def test_router_shape_and_labels():
    with np.load(MODELS / "router.npz", allow_pickle=False) as state:
        assert tuple(state["labels"]) == LABELS
        assert state["lid"].shape == (3107, 2)
        assert state["command"].shape == (3107, len(LABELS))
        assert np.all(state["scale"] > 0)


def test_early_check_runs_once_and_after_delay():
    e = Evidence()
    e.observe(0.32, "стой", [], True)
    assert not e.needs_check(0.36)
    assert e.needs_check(0.38)
    e.checked = True
    e.observe(0.56, "стой", [], True)
    assert not e.needs_check(0.68)
