from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from speechlab.frontend.echo import PriorEcho
from speechlab.frontend.features import BINS
from speechlab.recognition.fusion import SentenceBuffer
from speechlab.streaming.recovery import (
    Agreement,
    clean,
    queue_stats,
    recovered_audio,
    suffix,
)


def test_overlapping_evidence_recovers_aligned_suffix():
    buffer = SentenceBuffer(sensitive=True)
    agreement = Agreement()
    for i in range(16):
        sample = SimpleNamespace(audio=np.full(320, i, "f"), human=0.98)
        buffer.observe(sample, 0.55, i > 2, 0.02 * i)
        agreement.observe(0.91, 0.97)
    assert not buffer.confirmed
    consensus = SimpleNamespace(speech=0.97, address=0.3)
    audio = recovered_audio(buffer, 10, agreement, consensus)
    assert len(audio) == 3200
    assert audio[0] == 6 and audio[-1] == 15
    consensus.speech = 0.79
    assert recovered_audio(buffer, 10, agreement, consensus) is None


def test_two_peaks_at_different_times_do_not_qualify():
    agreement = Agreement()
    for i in range(16):
        agreement.observe(float(i < 8), float(i >= 8))
    assert not agreement.eligible(SimpleNamespace(speech=1, address=1))


def test_agreement_gap_and_lifetime():
    agreement = Agreement()
    for val in [1, 1, 0, 1, 0, 1] + [0] * 15:
        agreement.observe(val, val)
    assert agreement.best == 4
    assert Agreement().best == 0


@pytest.mark.parametrize("count", [0, -1, 2])
def test_suffix_rejects_unpaired_signal(count):
    with pytest.raises(ValueError):
        suffix(deque([np.zeros(320)]), count)


def test_cleanup_needs_valid_blocks_and_playback():
    audio = np.arange(640, dtype="f") * 0.0001
    history = deque([np.ones(320), np.zeros(320), np.zeros(320)])
    assert clean(audio, history) is audio
    with pytest.raises(ValueError):
        clean(audio[:-1], history)


def test_previous_frames_only_and_residual_after_silence():
    filt = PriorEcho()
    rng = np.random.default_rng(815)
    ref = np.exp(1j * rng.normal(size=BINS)).astype("F")
    near = 0.2 * np.exp(1j * rng.normal(size=BINS)).astype("F")
    for _ in range(4):
        np.testing.assert_array_equal(filt.filter(near, ref), near)
    for _ in range(30):
        result = filt.filter(0.2 * ref, ref)
    assert np.linalg.norm(result) < 0.3 * np.linalg.norm(0.2 * ref)
    np.testing.assert_array_equal(filt.filter(near, ref * 0), near)


def test_waiting_added_per_frame_before_percentiles():
    p = queue_stats([22, 25, 40], [300, 4, 0])
    assert p["front_over_50_ms"] == 1 and p["input_blocks"] == 3
    assert p["front_with_queue_ms"]["max"] == 322
    with pytest.raises(ValueError):
        queue_stats([25], [])


def test_echo_path_change_never_injects_playback_into_silence():
    filt = PriorEcho()
    rng = np.random.default_rng(16)
    ref = np.exp(1j * rng.normal(size=BINS)).astype("F")
    for _ in range(32):
        filt.filter(0.2 * ref, ref)
    np.testing.assert_array_equal(filt.filter(ref * 0, ref), ref * 0)
    for _ in range(10):
        residual = 0.1 * np.exp(1j * rng.normal(size=BINS)).astype("F")
        assert (abs(filt.filter(residual, ref)) <= abs(residual)).all()
