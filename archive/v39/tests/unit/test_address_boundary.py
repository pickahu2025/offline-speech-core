from pathlib import Path

import numpy as np
import pytest

from speechlab.detection.boundary import Boundary, TurnState, direction
from speechlab.frontend.features import BINS, WIDTH
from speechlab.streaming.segment import Segmenter

MODELS = Path(__file__).resolve().parents[2] / "models"


def test_direction_streaming():
    rng = np.random.default_rng(44)
    z = (rng.normal(size=(4, 5, BINS)) + 1j * rng.normal(size=(4, 5, BINS))).astype("F")
    reference = direction(z)
    assert reference.shape == (4, 36)
    np.testing.assert_allclose(reference, np.stack([direction(x) for x in z]))
    z[:, 4] = 0
    np.testing.assert_allclose(reference, direction(z))
    assert not direction(z * 0).any()


def test_boundary_is_causal_and_resettable():
    net = Boundary(MODELS / "boundary_12.onnx")

    def stream():
        s = net.stream()
        return np.asarray(
            [s.push(np.full(WIDTH, i, "f"), np.zeros((5, BINS), "F")) for i in range(8)]
        )

    a = stream()
    assert np.isfinite(a).all() and (a >= 0).all() and (a <= 1).all()
    np.testing.assert_array_equal(a, stream())


def test_turn_state_carries_weighted_score():
    turn = TurnState()
    turn.update(1.0, 0.9)
    turn.update(0.5, 0.3)
    assert turn.score() == pytest.approx(0.7)
    assert TurnState().score() == 0


@pytest.mark.parametrize(
    "mode,expected", [("fixed", False), ("brief", False), ("adaptive", True)]
)
def test_adaptive_pause_respects_long_phrases(mode, expected):
    seg = Segmenter()
    seg.active = True
    seg.start = 0
    seg.last = 1.6
    state = TurnState()
    for value in [1] * 6 + [0] * 4:
        state.update(value, 0.8)
    assert state.complete(seg, 1.74, mode) == expected
    assert state.complete(seg, 1.73, mode) is False
    assert state.complete(seg, 2.02, mode) is True


def test_extend_when_second_detector_still_active():
    seg = Segmenter()
    seg.active = True
    seg.last = 1.3
    t = TurnState()
    for _ in range(6):
        t.update(0.99, 0.7)
    assert not t.complete(seg, 1.58, "brief")
    assert t.complete(seg, 1.58, "fixed")
    assert t.complete(seg, 1.72, "brief")
