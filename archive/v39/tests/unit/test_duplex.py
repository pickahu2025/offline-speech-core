from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from speechlab.detection.duplex import INPUT, Consensus, Duplex, combine, descriptor
from speechlab.frontend.constants import TAPS
from speechlab.frontend.features import BANDS, BINS, WIDTH, analyse
from speechlab.frontend.loopback import ReferenceStream, suppress_overlap
from speechlab.frontend.spatial import suppress
from speechlab.streaming.segment import Segmenter

ROOT = Path(__file__).resolve().parents[2]


def test_model_reload_and_stream_boundaries():
    net = Duplex(ROOT / "models/duplex.onnx")
    a, b = (net.stream(), net.stream())
    x = np.full(WIDTH, -12, dtype="f")
    z = np.zeros((5, BINS), "F")
    assert descriptor(x, z).shape == (INPUT,)
    outputs, playing = a.push(x, z)
    assert outputs.shape == (BANDS + 3,) and (not playing)
    assert np.all((0 <= outputs) & (outputs <= 1))
    np.testing.assert_array_equal(outputs, b.push(x, z)[0])
    x[BANDS] = 0
    assert a.push(x, z)[1]
    x[BANDS] = -12
    assert all((a.push(x, z)[1] for _ in range(14)))
    assert not a.push(x, z)[1]
    assert not b.push(x, z)[1]


def test_spatial_coefficient_order():
    rng = np.random.default_rng(16)
    z = (rng.normal(size=(5, BINS)) + 1j * rng.normal(size=(5, BINS))).astype("F")
    h = rng.normal(size=(TAPS - 1, BINS)).astype("F")
    weights = np.load(ROOT / "models/spatial.npy", allow_pickle=False)
    assert weights.shape == (BINS, TAPS + 3)
    expected = analyse(z[None], h, weights)[1][0]
    np.testing.assert_allclose(suppress(z, h, weights), expected, atol=2e-06)


@pytest.mark.parametrize(
    ("text", "ref", "expected"),
    [
        ("Включи чайник", "погода хорошая", "Включи чайник"),
        ("синий автобус стой", "синий автобус", "стой"),
        ("СТОП", "стоп", "СТОП"),
        ("рыжая ёлка", "рыжая елка", ""),
        ("да", "да", "да"),
        ("я вижу тебя", "", "я вижу тебя"),
        ("мой ответ нет", "у меня нет", "мой ответ нет"),
        ("человек говорит", "человек говорит", ""),
    ],
)
def test_reference_alignment(text, ref, expected):
    assert suppress_overlap(text, ref) == expected


def test_skip_idle_reference():
    model = Mock()
    stream = ReferenceStream(model)
    for _ in range(500):
        stream.observe(np.zeros(320, "f"), True)
    assert len(stream.buffer) == 24
    assert stream.filter("тестовая фраза") == "тестовая фраза"
    model.create_stream.assert_not_called()


def test_stop_requires_independent_support():
    state = Consensus()
    route = {"command": "stop", "p_command": 0.61}
    for _ in range(6):
        state.observe(np.ones(BANDS + 3, "f"), True)
    assert state.resolve("так", "ru", route, 1.0, {}) == ("stop", "en")
    assert state.resolve("нет", "ru", route, 1.0, {}) == ("нет", "ru")
    assert state.resolve("текст", "ru", route, 3.0, {}) == ("текст", "ru")
    assert state.resolve("текст", "ru", {}, 1.0, {}) == ("текст", "ru")
    assert state.resolve("текст", "ru", route, 1.0, {"стой": 0.4}) == ("текст", "ru")
    assert state.resolve("стой", "ru", route, 1.0, {}) == ("стой", "ru")
    state.playback = 0
    assert state.resolve("текст", "ru", route, 1.0, {}) == ("текст", "ru")


def test_duplex_silence():
    state = Consensus()
    seg = Segmenter()
    seg.active = True
    seg.last = 0.5
    turn = SimpleNamespace(present=7, quiet=4)
    for _ in range(4):
        state.observe(np.zeros(35, "f"), False)
    assert state.complete(seg, 0.68, turn)
    assert not state.complete(seg, 0.66, turn)
    turn.quiet = 1
    assert not state.complete(seg, 0.68, turn)
    assert state.complete(seg, 0.78, turn)
    assert state.resolve("фон", "ru", {}, 1.0, {}) == ("", "none")
    assert state.resolve("хватит", "ru", {}, 1.0, {}) == ("хватит", "ru")


def test_ablation_controls():
    scores = np.ones(35, "f")
    assert combine(0.2, 0.3, scores, False, "joint") == (0.2, 0.3)
    assert combine(0.2, 0.3, scores, True, "mask") == (0.2, 0.3)
    assert combine(0, 0, scores, True, "joint") == (0.45, 0.45)
