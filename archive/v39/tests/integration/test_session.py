import subprocess
import sys
from pathlib import Path

import pytest

from speechlab.models import ModelRegistry


@pytest.mark.models
def test_separate_sessions():
    registry = ModelRegistry(Path("models"))
    if not all(registry.location(k).is_file() for k in registry.required_models("asr")):
        pytest.skip("ASR weights missing")
    code = """
from speechlab import SpeechEngine
from speechlab.audio import PcmSource,AudioBlock
from io import BytesIO
import numpy as np
import socket
engine=SpeechEngine.from_config()
try:
    socket.socket()
except PermissionError:pass
else:raise AssertionError('Network isolation inactive')
for count in (1,15):
    with engine.new_session() as s:
        assert not list(s.process(PcmSource(BytesIO(bytes(3840*count)))))
        assert s.flush()==()
        assert s.state.sample_offset==320*count
        assert s.state.turn.segment.frames==[]
    assert s.closed
with engine.new_session() as s:
    try:s.process_block(AudioBlock(np.zeros((320,6),'f'),320,320))
    except ValueError:pass
    else:raise AssertionError('Skipped block accepted')
    try:engine.new_session().start()
    except RuntimeError:pass
    else:raise AssertionError('Concurrent use accepted')
assert engine.stats()['blocks']==16
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
