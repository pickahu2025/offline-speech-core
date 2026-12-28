from types import SimpleNamespace as Record

import pytest

from speechlab.detection.evidence import Evidence
from speechlab.detection.release import Release
from speechlab.streaming.prefill import Prefill


@pytest.mark.parametrize(
    "playing,stop,allowed", [(1, 0, False), (0, 0.3, False), (0, 0.29, True)]
)
def test_protects_short_commands(playing, stop, allowed):
    turn = Record(present=7, quiet=4)
    consensus = Record(playback=playing, stop=stop, silence=3)
    seg = Record(active=True, last=0.6, start=0.1)
    gate = Release("guarded")
    gate.run = 3
    assert gate.close(seg, 0.68, turn, consensus) is allowed
    draft = Prefill("guarded")
    buf = Record(confirmed=True)
    evidence = Evidence()
    assert draft.eligible(seg, 0.68, buf, turn, consensus, evidence) is allowed
    evidence.partial["stop"] = 0.56
    assert not draft.eligible(seg, 0.68, buf, turn, consensus, evidence)
