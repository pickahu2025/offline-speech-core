from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from speechlab.recognition.preview import (
    PreviewStream,
    direct_command,
    direct_english,
    reconcile,
    statistics,
)


def dummy():

    def run(_, feed):
        x = feed["x"][:, ::4, :].mean(axis=2, keepdims=True)
        return (np.repeat(x, 512, axis=2) + feed["counter"], feed["counter"] + 1)

    return SimpleNamespace(
        names=("x", "counter"),
        zero=[np.zeros(1, dtype="f")],
        net=SimpleNamespace(run=Mock(side_effect=run)),
    )


@pytest.mark.parametrize("length", [320, 10100, 12480, 32780])
def test_stream_prefix_and_tail(length):
    x = np.random.default_rng(length).normal(0, 0.2, length).astype("f")
    m = dummy()
    a, b = (PreviewStream(m), PreviewStream(m))
    a.push(x)
    expected = a.finish()
    assert expected.shape == (2560,)
    b.push(x[:8000])
    assert b.index == 0
    for j in range(8000, len(x), 320):
        b.push(x[j : j + 320])
    np.testing.assert_array_equal(expected, b.finish())
    with pytest.raises(RuntimeError):
        b.finish()
    with pytest.raises(RuntimeError):
        b.push(x)
    assert m.zero[0][0] == 0


@pytest.mark.parametrize("shape", [(0, 512), (2, 513), (5,), (1, 512, 1)])
def test_bad_stats(shape):
    with pytest.raises(ValueError):
        statistics(np.zeros(shape))


def test_empty_stream():
    with pytest.raises(ValueError):
        PreviewStream(dummy()).finish()


def test_english_gate():
    assert direct_english(1.65, 0.75, 0.1, [], "cascade")
    assert not direct_english(1.649, 0.75, 0.7, [], "cascade")
    assert not direct_english(1.65, 0.75, 0.7, ["stop"], "cascade")
    assert not direct_english(2, 0.76, 0.5, [], "route")


def test_early_commands():
    assert direct_command("да", 0.99, 0.9, [])
    assert not direct_command("other", 0.999, 0.9, [])
    assert not direct_command("нет", 0.99, 0.9, ["стой"])
    assert not direct_command("stop", 0.999, 0.9, [])
    assert direct_command("stop", 0.999, 0.9, ["stop"])
    assert not direct_command("to stop", 0.999, 0.9, ["stop"])


@pytest.mark.parametrize(
    "english,family,binary,expected",
    [
        (0.9, 0.6, 0.95, "stop"),
        (0.899, 0.6, 0.95, "no"),
        (0.91, 0.59, 0.95, "no"),
        (0.93, 0.6, 0.94, "no"),
    ],
)
def test_cascade_requires_all_three(english, family, binary, expected):
    route = {}
    assert reconcile(
        "no", "en", route, "to stop", 0.56, 1.2, [], english, "cascade", family, binary
    ) == (expected, "en")
    assert (route.get("source") == "dual_stop") == (expected == "stop")


def test_preserve_positive_and_long_phrase():
    for text in ("стой", "сообщи мне время", "нет ответа"):
        assert reconcile(
            text, "ru", {}, "to stop", 0.56, 1, [], 0.95, "cascade", 0.7, 0.99
        ) == (text, "ru")
    assert reconcile("no", "en", {}, "нет", 0.75, 1, [], 0.15, "cascade") == (
        "нет",
        "ru",
    )
