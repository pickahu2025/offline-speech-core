import pytest

from speechlab.recognition.language_fallback import fallback


@pytest.mark.parametrize("reason", ["presence", "playback"])
def test_reserve_language(reason):
    row = {"text": "", "lang": "none", "addressed": "no"}
    trace = [{"discarded": reason, "route": {"original_en": 0.9}}]
    assert fallback(row, trace) == {**row, "lang": "en"}
    trace.append({"discarded": reason, "route": {"original_en": 0.0}})
    assert fallback(row, trace) == {**row, "lang": "ru"}
    for other in ({"text": "yes", "lang": "en"}, {"text": "", "lang": "ru"}):
        assert fallback(other, trace) == other
    assert row["lang"] == "none"


@pytest.mark.parametrize(
    "reason", ["reference", "reserved", "empty_decode", "duplex", "unconfirmed", ""]
)
def test_no_language_on_unverified_candidates(reason):
    row = {"text": "", "lang": "none"}
    assert fallback(row, [{"discarded": reason, "route": {"original_en": 1.0}}]) == row


def test_no_invalid_probability():
    with pytest.raises(ValueError):
        fallback(
            {"text": "", "lang": "none"},
            [{"discarded": "presence", "route": {"original_en": 1.01}}],
        )
