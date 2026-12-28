from types import SimpleNamespace as Record

import numpy as np
import pytest

from speechlab.detection.evidence import Evidence
from speechlab.detection.release import Release
from speechlab.recognition.router import Router
from speechlab.streaming.prefill import Prefill


@pytest.mark.parametrize("invalid", [float("nan"), -0.01, 1.01, float("inf")])
def test_scores_checked(invalid):
    endpoint = Release("safe")
    with pytest.raises(ValueError):
        endpoint.observe(True, invalid, 0)
    with pytest.raises(ValueError):
        endpoint.observe(False, 1, invalid)


@pytest.mark.parametrize(
    "mode,required,elapsed", [("safe", 3, 0.08), ("rapid", 2, 0.04)]
)
def test_run_duration_and_reset(mode, required, elapsed):
    gate = Release(mode)
    seg = Record(active=True, start=0, last=0.82)
    turn = Record(present=8, quiet=4)
    duplex = Record(silence=3)
    for _ in range(required):
        assert not gate.close(seg, 1.02, turn, duplex)
        gate.observe(True, 0.06, 0.94)
    assert not gate.close(seg, seg.last + elapsed - 0.01, turn, duplex)
    assert gate.close(seg, seg.last + elapsed, turn, duplex)
    gate.observe(True, 0.94, 0.1)
    assert not gate.close(seg, 1.02, turn, duplex)
    gate.observe(False, 0.05, 0.95)
    assert gate.run == 0


def test_background_alone_cannot_end_turn():
    gate = Release("safe")
    gate.run = 12
    seg = Record(active=True, start=0, last=1.0)
    assert not gate.close(seg, 1.26, Record(present=3, quiet=9), Record(silence=8))
    assert not gate.close(seg, 1.26, Record(present=8, quiet=0), Record(silence=8))
    assert not gate.close(seg, 1.26, Record(present=8, quiet=8), Record(silence=0))


@pytest.mark.parametrize("mode", ["early", "deferred"])
def test_prefill_is_bound_to_speech_frames_and_events(mode):
    calls = []

    class Encoder:
        def infer(self, audio):
            calls.append(audio.copy())
            return ("features",)

    seg = Record(active=True, frames=[np.arange(12, dtype="f")], start=0.02, last=0.6)
    engine = Record(router=Record(encoder=Encoder()), votes=np.array([5, 1]))
    buffer = Record(select=lambda *a, **kw: None, trim=lambda n: 0, confirmed=True)
    evidence = Evidence()
    snapshot = Prefill(mode)
    turn = Record(present=5, quiet=2)
    duplex = Record(silence=4)
    assert not snapshot.eligible(seg, 0.66, buffer, turn, duplex, evidence)
    assert snapshot.eligible(seg, 0.68, buffer, turn, duplex, evidence)
    snapshot.capture(seg, buffer, evidence, engine, iter([0.71, 0.85]).__next__)
    assert len(calls) == int(mode == "early")
    assert snapshot.trace(True)["start_s"] == (0.71 if mode == "early" else None)
    audio = np.arange(20, dtype="f")
    assert snapshot.matches(seg, audio, None, evidence)
    assert not snapshot.eligible(seg, 0.76, buffer, turn, duplex, evidence)
    assert not snapshot.matches(seg, audio, audio, evidence)
    assert not snapshot.matches(seg, audio[2:], None, evidence)
    assert not snapshot.matches(seg, audio[:7], None, evidence)
    seg.last = 0.7
    assert not snapshot.matches(seg, audio, None, evidence)
    seg.last = 0.6
    evidence.neural["stop"] = 0.71
    assert not snapshot.matches(seg, audio, None, evidence)


def test_router_rejects_stale_identity():

    class Encoder:
        def infer(self, audio):
            raise RuntimeError("fresh inference")

    audio = np.arange(24, dtype="f")
    dummy = Record(prepared=(audio, (), audio[:12]), encoder=Encoder())
    with pytest.raises(RuntimeError, match="fresh inference"):
        Router.predict(dummy, audio.copy())


@pytest.mark.parametrize("kind", [Prefill, Release])
def test_unknown_strategy_rejected(kind):
    with pytest.raises(ValueError):
        kind("unknown")


@pytest.mark.parametrize("quiet,silence", [(0, 4), (2, 0), (0, 0)])
def test_resumed_secondary_speech_permanently_invalidates(quiet, silence):
    draft = Prefill("deferred")
    seg = Record(last=0.6)
    evidence = Evidence()
    draft.last = seg.last
    draft.key = draft.signature(evidence)
    draft.audio = np.ones(5)
    draft.branch = False
    assert draft.matches(seg, np.ones(10), None, evidence)
    draft.observe(seg, Record(quiet=quiet), Record(silence=silence))
    assert not draft.matches(seg, np.ones(10), None, evidence)
    draft.observe(seg, Record(quiet=7), Record(silence=7))
    assert not draft.matches(seg, np.ones(10), None, evidence)
