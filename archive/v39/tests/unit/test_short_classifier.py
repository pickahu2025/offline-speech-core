from pathlib import Path
from types import SimpleNamespace

import numpy as np

from speechlab.core.common import HOP
from speechlab.detection.evidence import Evidence
from speechlab.detection.vad import Detector
from speechlab.recognition.fusion import (
    SentenceBuffer,
    ShortClassifier,
    ShortVote,
    accepts_short,
)
from speechlab.streaming.segment import Segmenter

PROJECT = Path(__file__).resolve().parents[2]
MODELS = PROJECT / "models"


def test_repeated_classifier_does_not_confirm_stop():
    assert not accepts_short(ShortVote("stop", 0.67, 0.01), "stop", {}, True)
    assert accepts_short(ShortVote("stop", 0.55, 0.01), "other", {"stop": 0.2}, True)
    assert not accepts_short(
        ShortVote("stop", 0.55, 0.01), "other", {"стой": 0.2}, True
    )
    assert not accepts_short(ShortVote("нет", 0.99, 0.01), "нет", {}, False)
    assert not accepts_short(ShortVote("noise", 0.99, 0.99), "noise", {}, True)


def test_short_classifier_real_weights():
    head = ShortClassifier(MODELS / "commands.npz")
    vote = head(head.mean)
    assert vote.word in head.labels and 0 <= vote.noise <= vote.confidence <= 1


def test_reused_features_and_independent_state():
    rng = np.random.default_rng(42)
    with np.load(MODELS / "frontend.npz", allow_pickle=False) as data:
        w = data["echo"]
    a = Detector(MODELS, w)
    b = Detector(MODELS / "sentence", w)
    primary = a.stream()
    companion, control = (b.stream(), b.stream())
    for _ in range(20):
        x = rng.normal(0, 0.05, (HOP, 6)).astype("f")
        features, residual = primary.front.analyse(x)
        primary.advance(features, residual)
        y = companion.advance(features, residual)
        expect = control.push(x)
        np.testing.assert_array_equal(y.audio, expect.audio)
        assert y.human == expect.human


def test_short_or_already_confirmed_stays_with_primary():
    s = SentenceBuffer()
    frame = SimpleNamespace(audio=np.ones(HOP), human=0.93)
    e = Evidence()
    for _ in range(9):
        assert s.observe(frame, 0.0, False, 0) == 0
    assert s.observe(frame, 0.0, False, 0) > 0.88
    assert s.select([None], e, 0.8) is None
    s.observe(frame, 0.1, True, 1.3)
    assert len(s.select([None] * 2, e, 1.3)) == 2 * HOP
    e.accept(["стой"], "joint", 1.3, None)
    assert s.select([None] * 2, e, 2.1) is None
    s.reset()
    assert not s.frames and (not s.long) and (not s.votes.any())


def test_endpoint_is_real_seconds():
    seg = Segmenter(200)
    for i in range(1, 6):
        seg.feed(np.zeros(HOP), 1, i * 0.02)
    assert not seg.complete(0.28)
    assert seg.complete(0.3)


def test_sensitive_onset_resets():
    buf = SentenceBuffer(sensitive=True)
    frame = SimpleNamespace(audio=np.zeros(HOP), human=0.91)
    assert buf.observe(frame, 0.2, False, 0) == 0.91
    assert not buf.confirmed
    for _ in range(3):
        buf.observe(frame, 0.91, True, 0.1)
    assert buf.confirmed
    buf.reset()
    assert not buf.confirmed and (not buf.primary)


def test_asymmetric_preroll_keeps_primary_history():
    buf = SentenceBuffer(sensitive=True)
    for i in range(50):
        frame = SimpleNamespace(audio=np.zeros(HOP), human=float(i >= 20))
        buf.observe(frame, float(i >= 22), i >= 23, (i - 23) * 0.02)
    assert buf.confirmed_at == 25
    assert buf.trim(12 + 50 - 23) == 2
    assert buf.trim(12 + 50 - 25) == 0
    buf.reset()
    assert buf.trim(4) == 0 and buf.confirmed_at is None
