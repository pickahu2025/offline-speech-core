from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from speechlab.streaming.context_buffer import (
    ContextBuffer,
    descriptors,
    features,
)

EVIDENCE = SimpleNamespace(neural=False, partial=False, accepted=False)


def capture(mode, opening, op, playing=False):
    selector = SimpleNamespace(mode=mode, score=op, counts=Counter())
    buf = ContextBuffer(True, selector)
    for i in range(opening + 70):
        block = np.full((320, 6), i + 1, "f")
        block[:, 5] = int(playing)
        buf.capture(block, i >= opening)
        buf.observe(
            SimpleNamespace(human=1, audio=block[:, 1].copy()), 1, i >= opening, 1.5
        )
    return (buf, list(buf.frames)[-(min(12, opening) + 70) :])


@pytest.mark.parametrize("opening", [3, 12, 13, 35, 36, 37, 600])
def test_capture_and_reset(opening):
    buf, frames = capture("adaptive", opening, lambda _: 0.8)
    out = buf.select(frames, EVIDENCE, 1.5)
    extra = min(24, max(0, opening - 12))
    assert len(out) == 320 * (len(frames) + extra)
    np.testing.assert_array_equal(
        out[::320], np.arange(max(0, opening - 36) + 1, opening + 71)
    )
    assert buf.selector.counts["frames"] == extra
    buf.reset()
    assert (
        buf.choice is None
        and (not buf.frames)
        and (not buf.raw)
        and (buf.frozen is None)
    )


def test_same_prefix_different_audio():
    outputs = []
    for mode in ("adaptive", "silence"):
        buf, frames = capture(mode, 50, lambda _: 0.6)
        outputs.append(buf.select(frames, EVIDENCE, 1.5))
        with pytest.raises(ValueError):
            features(descriptors(buf.frozen), 0)
        buf.selector.score = lambda _: pytest.fail("Repeated decision")
        np.testing.assert_array_equal(buf.select(frames, EVIDENCE, 1.5), outputs[-1])
    assert np.all(outputs[0][: 24 * 320] > 0)
    assert not outputs[1][: 24 * 320].any()
    np.testing.assert_array_equal(outputs[0][24 * 320 :], outputs[1][24 * 320 :])


def test_echo_guard_and_short_phrases():
    buf, frames = capture(
        "ambient", 40, lambda _: pytest.fail("Skipped selector"), True
    )
    np.testing.assert_array_equal(
        buf.select(frames, EVIDENCE, 1.5), np.concatenate(frames)
    )
    assert buf.select(frames, EVIDENCE, 0.8) is None
    assert buf.choice is None
