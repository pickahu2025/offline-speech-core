from types import SimpleNamespace as NS

import pytest

from speechlab.streaming.pause_confirmation import unsettled


def packet():
    return (
        NS(active=True, start=0.0, last=2.0, pause=0.28, frames=[]),
        NS(neural={}, partial={}, accepted={}),
    )


@pytest.mark.parametrize("key", ["neural", "accepted", "partial"])
def test_stop_bypasses_wait(key):
    seg, ev = packet()
    turn, duplex = (NS(quiet=2), NS(silence=0))
    assert unsettled(seg, 2.28, turn, duplex, ev)
    getattr(ev, key)["stop"] = 1.0
    assert not unsettled(seg, 2.28, turn, duplex, ev)


def test_hold_limits():
    seg, ev = packet()
    turn, duplex = (NS(quiet=2), NS(silence=0))
    assert not unsettled(seg, 2.38, turn, duplex, ev)
    duplex.silence = 2
    assert not unsettled(seg, 2.28, turn, duplex, ev)
    seg.start = 0.8
    assert not unsettled(seg, 2.28, NS(quiet=0), duplex, ev)
