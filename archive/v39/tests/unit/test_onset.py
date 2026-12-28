from pathlib import Path

import numpy as np
import pytest

from speechlab.detection.presence import Presence
from speechlab.detection.speech_onset import Opening, StreamingVoice, reserved
from speechlab.streaming.segment import Segmenter


class Spatial:
    bank = np.zeros((13, 321, 3), "F")

    def predict(self, features, state):
        return (0.99, state)


class Voice:
    def __init__(self, value=0.99):
        self.value = value

    def run(self, names, feed):
        return (np.array([[self.value]], "f"), feed["state"] + 1)


class Sequence:
    def __init__(self, engine):
        self.activity = Opening(Spatial(), engine)
        self.seg = Segmenter()
        self.tick = 0

    def step(self, probability=0, playback=False):
        self.tick += 1
        block = np.zeros((320, 6), "f")
        block[:, 5] = playback
        p = self.activity.step(block, np.zeros((5, 321), "F"), probability, self.seg)
        self.seg.feed(block[:, 0], p, self.tick * 0.02)
        if self.seg.active and (not self.activity.regular):
            self.activity.opened = True
        return p


@pytest.mark.parametrize("engine,frames", [(None, 4), (Voice(), 5)])
def test_stop_pending_lift_on_playback(engine, frames):
    s = Sequence(engine)
    for _ in range(frames):
        s.step()
    assert not s.seg.active and sum(s.seg.evidence) == 2
    assert s.step(0.8, playback=True) == 0.8
    assert not s.seg.active and sum(s.seg.evidence) == 1
    if engine:
        assert not s.activity.voice.recent
        assert not s.activity.voice.state.any()
    for _ in range(19):
        assert s.step() == 0
    assert s.step() > 0.93


@pytest.mark.parametrize("engine", [None, Voice(), Voice(0)])
def test_preserve_natural_votes(engine):
    s = Sequence(engine)
    for p in (0, 0, 0.8, 0.9):
        s.step(p)
    s.step(0.85, playback=True)
    assert s.seg.active and s.activity.regular and (not s.activity.opened)


@pytest.mark.parametrize("engine", [None, Voice()])
def test_existing_turn_survives_playback(engine):
    s = Sequence(engine)
    for _ in range(8):
        s.step()
    assert s.seg.active and s.activity.opened and s.activity.admit()
    assert s.step(playback=True) == 0
    assert s.seg.active and (not s.activity.regular)


def test_block_without_second_voice():
    s = Sequence(Voice(0.49))
    for _ in range(22):
        assert s.step() == 0
    assert not s.seg.active
    assert s.activity.blocked == s.activity.spatial_only == 20
    s.activity.reset_turn()
    assert s.activity.lifted == s.activity.blocked == s.activity.spatial_only == 0


@pytest.mark.parametrize(
    "text", ["'SpeechLab'!", "Спичлабс.", "спичлаб!", "STOP", "«стой»", "'Хватит'", "стоп."]
)
def test_protected_word(text):
    assert reserved(text)
    assert not reserved("Chatting about a bus stopover")


def test_silero_windows():
    model = Presence(Path(__file__).resolve().parents[2] / "models/silero_vad.onnx")
    samples = np.random.default_rng(42).normal(0, 0.03, 320 * 40).astype("f")
    reference = model.probabilities(samples)[0]
    voice = StreamingVoice(model.engine)
    for i, block in enumerate(samples.reshape(-1, 320), 1):
        active = voice.push(block)
        stop = i * 320 // 512
        recent = reference[max(0, stop - 6) : stop]
        np.testing.assert_allclose(list(voice.recent), recent, atol=1e-06)
        assert active == (np.count_nonzero(recent >= 0.5) >= 2)
