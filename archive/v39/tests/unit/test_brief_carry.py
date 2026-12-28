from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from speechlab.streaming.context_buffer import ContextBuffer
from speechlab.streaming.segment import Segmenter


def run(history, opening, voice, reference):
    opts = SimpleNamespace(mode="ambient", score=lambda x: 1.0, counts=Counter())
    seg = Segmenter()
    buf = ContextBuffer(False, opts)
    for i in range(history):
        x = np.full((320, 6), -(i + 1), dtype="f")
        seg.history.append(x[:, 0])
        buf.frames.append(x[:, 0])
        buf.raw.append(x[:, 1:])
    buf.count = history
    buf.command_prefix = history
    for i in range(opening + voice):
        x = np.full((320, 6), i + 1, dtype="f")
        if not reference:
            x[:, 5] = 0
        p = float(i >= opening - 3)
        buf.capture(x, seg.active)
        frame = SimpleNamespace(audio=x[:, 0], human=p)
        prob = buf.observe(frame, p, seg.active, seg.last - seg.start)
        seg.feed(x[:, 0], prob, (i + 1) * 0.02)
    assert seg.opened_at == pytest.approx(opening * 0.02)
    out = buf.select(seg.frames, SimpleNamespace(accepted=False), seg.last - seg.start)
    buf.reset()
    assert buf.command_prefix == buf.skip_raw == 0
    return (out, seg.frames)


@pytest.mark.parametrize("opening", [3, 10, 12, 13, 35, 39, 42, 60])
@pytest.mark.parametrize("history", [1, 3, 5])
@pytest.mark.parametrize("reference", [True, False])
def test_command_only_history(history, opening, reference):
    expected, _ = run(0, opening, 80, reference)
    actual, _ = run(history, opening, 80, reference)
    assert expected is not None
    np.testing.assert_array_equal(actual, expected)
    short, frames = run(history, opening, 12, reference)
    assert short is None
    assert len(frames) == 12 + min(12, opening + history)
    assert bool(frames[0][0] < 0) == (opening < 12)
