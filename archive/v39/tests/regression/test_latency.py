import pytest

from evaluation.performance import distribution, performance
from evaluation.quality import latency
from evaluation.regression import paired_clock

pytestmark = [pytest.mark.unit, pytest.mark.regression]


def test_lost_response_not_speedup():
    before = {"A": 1.9, "B": 0.8, "C": 0.2, "D": 0.3}
    after = {"B": 0.8, "C": 0.1, "D": 0.5, "E": 0.2}
    result = paired_clock(before, after)
    assert (result["n"], result["lost"], result["gained"]) == (3, 1, 1)
    assert result["faster"] == result["slower"] == result["tied"] == 1
    assert result["delta_s"]["p50"] == 0
    assert paired_clock({"A": 1.0}, {})["delta_s"] == {"n": 0}


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_bad_timing(value):
    with pytest.raises(ValueError):
        distribution([value])


def test_early_eos_is_preserved():
    labels = {
        "one": dict(addressed="yes", speech_end_s="1.4"),
        "two": dict(addressed="no", speech_end_s="6.8"),
    }
    rows = {"one": dict(eos_s="1.1", text_s=""), "two": dict(eos_s=8.2, text_s=9.1)}
    report = latency(labels, rows)
    assert report["eos_s"]["p95"] == pytest.approx(-0.3)
    assert report["text_s"] == {"n": 0}


@pytest.fixture
def stats():
    return {
        "wall_s": 3.1,
        "audio_s": 3.0,
        "cpu_s": 0.9,
        "peak_mib": 4.2,
        "stats": {"blocks": 150},
        "expected_blocks": 150,
        "tdt_calls": 1,
    }


def test_drop_is_not_allowed(stats):
    stats["stats"]["blocks"] -= 1
    with pytest.raises(ValueError):
        performance([stats], {}, {}, True)


def test_fast_mode_cannot_claim_latency(stats):
    events = {"synthetic": [{"input_s": 1.0, "text_s": 1.2}]}
    measured = performance([stats], events, {"text_n": 1}, True)
    fast = performance([stats], events, {"text_n": 1}, False)
    assert measured["input_to_text_s"]["p90"] == pytest.approx(0.2)
    assert measured["lost_blocks"] == 0
    assert fast["endpoint"] == {} and fast["input_to_text_s"] is None
