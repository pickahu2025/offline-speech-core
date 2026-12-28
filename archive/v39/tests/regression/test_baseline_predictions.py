"""Small synthetic examples only. No external weights or recordings."""

from __future__ import annotations

import pytest

from evaluation.__main__ import arguments
from evaluation.data import eligible, identifiers, load_csv, split
from evaluation.quality import official
from evaluation.regression import compare
from evaluation.timeline import verify_trace

pytestmark = [pytest.mark.unit, pytest.mark.regression]


def test_disjoint_groups():
    rows = [{"id": str(j), "speaker": f"p{j}", "source": f"s{j}"} for j in range(60)]
    rows[0]["speaker"] = "p0|p3"
    rows[2]["source"] = "s2|s3"
    tr, va = split(rows, 51, 0.2)
    assert not set().union(*map(identifiers, tr)) & set().union(*map(identifiers, va))
    assert split(rows, 51, 0.2) == (tr, va)
    assert {r["id"] for r in tr} == {r["id"] for r in split(rows[::-1], 51, 0.2)[0]}


def test_speechocean_mixed_sources():
    row = {"split": "dev", "source": "speechocean762:first|speechocean762:second"}
    assert not eligible(row, {"first"})
    assert eligible(row, {"first", "second"})
    row["source"] = "local:sample|speechocean762:third"
    assert not eligible(row, {"first", "second"})
    row["split"] = "test"
    with pytest.raises(ValueError):
        eligible(row, {"third"})


def test_unknown_scorer_is_never_run(tmp_path):
    (tmp_path / "metrics.py").write_text("raise SystemExit(0)")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        official(tmp_path, tmp_path, tmp_path / "missing.csv", [])


@pytest.mark.parametrize("raw", [b"id\nx\nx\n", b"id\n../unsafe\n", b"id\n/\n"])
def test_invalid_keys(raw):
    with pytest.raises(ValueError):
        load_csv(raw)


@pytest.mark.parametrize(
    "args",
    [
        ["live", "--fast"],
        ["benchmark", "--split", "test", "--jobs", "2"],
        ["benchmark", "--split", "test", "--baseline", "."],
        ["tts", "--fast"],
    ],
)
def test_private_modes(tmp_path, args):
    with pytest.raises(SystemExit):
        arguments([*args, "--task", str(tmp_path), "--output", str(tmp_path / "run")])


@pytest.fixture
def utterance():
    return {
        "text": "stop",
        "keywords": "stop",
        "lang": "en",
        "age_group": "",
        "addressed": "yes",
        "keyword_s": "1.11",
        "text_s": "1.11",
        "eos_s": "1.04",
    }, {
        "opened_s": 0.10,
        "start_s": 0.06,
        "end_s": 0.93,
        "last_active_s": 0.96,
        "input_s": 1.0,
        "processing_start_s": 1.01,
        "decision_s": 1.04,
        "decode_started_s": 1.05,
        "decode_finished_s": 1.1,
        "eos_s": 1.04,
        "text_s": 1.11,
        "issued_s": 1.11,
        "endpoint": "pause",
        "branch": "primary",
        "human_text": "stop",
        "lang": "en",
        "address_hidden": False,
        "discarded": "",
        "source": "final_asr",
        "confirmed": ["stop"],
        "route": {"source": "final_asr"},
    }


@pytest.mark.parametrize(
    "field", ["text", "lang", "eos_s", "text_s", "addressed", "keywords", "keyword_s"]
)
def test_edited_csv_rejected(utterance, field):
    row, event = utterance
    assert verify_trace(row, [event]) == event
    with pytest.raises(ValueError):
        verify_trace({**row, field: ""}, [event])


@pytest.mark.parametrize(
    "field,value",
    [
        ("decode_started_s", 1.12),
        ("start_s", 0.98),
        ("issued_s", 1.14),
        ("confirmed", []),
        ("decision_s", 1.02),
        ("input_s", float("nan")),
        ("branch", "unknown"),
        ("endpoint", "other"),
    ],
)
def test_reject_invalid_timeline(utterance, field, value):
    row, event = utterance
    with pytest.raises(ValueError):
        verify_trace(row, [{**event, field: value}])


@pytest.mark.parametrize(
    "field,value,group",
    [
        ("last_active_s", 0.95, "boundaries"),
        ("opened_s", 0.09, "boundaries"),
        ("start_s", 0.08, "boundaries"),
        ("confirmed", [], "stop_evidence"),
        ("source", "stream_kws", "stop_evidence"),
        ("lang", "ru", "segment_content"),
        ("route", {"source": "intent"}, "decoder_route"),
    ],
)
def test_segment_regression(utterance, field, value, group):
    row, event = utterance
    rows = {"demo": row}
    report = compare(rows, {"demo": [event]}, rows, {"demo": [{**event, field: value}]})
    assert not report["equivalent"] and report["differences"][group] == ["demo"]


def test_mismatched_recordings(utterance):
    row, event = utterance
    with pytest.raises(ValueError):
        compare({"x": row}, {"x": [event]}, {"x": row}, {"y": [event]})


def test_duration_is_not_content(utterance):
    row, event = utterance
    rows = {"demo": row}
    assert compare(
        rows,
        {"demo": [event]},
        {"demo": {**row, "text_s": "1.19"}},
        {"demo": [{**event, "text_s": 1.19}]},
    )["equivalent"]


def test_extra_stop_is_regression(utterance):
    row, event = utterance
    rows = {"demo": row}
    report = compare(rows, {"demo": [event]}, rows, {"demo": [event, event]})
    assert report["differences"]["segments"] == ["demo"]
    assert report["differences"]["stop_evidence"] == ["demo"]
