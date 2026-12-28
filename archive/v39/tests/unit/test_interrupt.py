from types import SimpleNamespace
from unittest.mock import Mock

from speechlab.detection.boundary import TurnState, endpoint
from speechlab.detection.duplex import Consensus
from speechlab.detection.stop import Interrupt
from speechlab.streaming.segment import Segmenter, Turn, prediction


def test_endpoint_time_describes_last_reported_text():
    heard = Turn(0, 0.8, "привет", "ru", 1, 1.1, [], None)
    ignored = Turn(2, 2.4, "", "none", 2.7, 2.8, [], None, human_text="пока")
    assert ignored.live()["text"] == "пока"
    row = prediction("a", [heard, ignored])
    assert (row["text"], row["eos_s"], row["text_s"]) == ("привет", 1, 1.1)
    assert prediction("a", [ignored])["eos_s"] == 2.7
    assert prediction("a", [ignored])["text_s"] == ""
    assert prediction("a", [])["eos_s"] == ""


def test_adaptive_is_not_overwritten():
    s = Segmenter()
    s.active = True
    s.last = 1.5
    turn = TurnState()
    turn.present = 7
    turn.quiet = 5
    duplex = Consensus()
    duplex.silence = 6
    assert endpoint(s, 1.66, turn, "adaptive", duplex) == "adaptive"
    assert endpoint(s, 1.66, turn, "joint", duplex) == "agreement"
    assert not endpoint(s, 1.66, turn, "fixed", duplex)
    assert endpoint(s, 1.78, turn, "fixed", duplex) == "pause"
    turn.quiet = 0
    assert not endpoint(s, 1.78, turn, "adaptive", duplex)
    assert endpoint(s, 1.92, turn, "adaptive", duplex)
    assert endpoint(s, 10, turn, "adaptive", duplex) == "limit"


def test_kws_duplex_and_cadence(monkeypatch):
    monkeypatch.setattr("speechlab.detection.stop.snapshot", lambda _: None)
    engine = SimpleNamespace(prefix=None, preview=Mock())
    engine.preview.predict.return_value = ("then stop", 0.99, 0.99, 0.99, 0.99)
    state = Interrupt()
    d = Consensus()
    d.stop = d.speech = 0.99
    assert not state.probe(22, engine, d)
    assert not state.probe(24, engine, d)
    assert not state.probe(26, engine, d)
    assert state.probe(32, engine, d) == ["stop"]
    assert engine.preview.predict.call_count == 2


def test_dev_cadence_rejects_one_spike_and_noise(monkeypatch):
    monkeypatch.setattr("speechlab.detection.stop.snapshot", lambda _: None)
    engine = SimpleNamespace(prefix=None, preview=Mock())
    state = Interrupt()
    d = Consensus()
    d.speech = 1
    d.stop = 0.12
    assert not state.probe(24, engine, d)
    assert not engine.preview.predict.called
    d.stop = 0.9
    for at, phrase in [(25, "хватит"), (33, "стой"), (41, "other"), (49, "stop")]:
        engine.preview.predict.return_value = (phrase, 0.95, 0.99, 0.97, 0.99)
        assert not state.probe(at, engine, d)
    assert state.probe(57, engine, d) == ["stop"]
    assert not state.probe(91, engine, d)
