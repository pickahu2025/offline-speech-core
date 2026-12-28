import numpy as np
import pytest

from speechlab.core.common import HOP, RATE
from speechlab.frontend.residual import suppress


def pair(size=2 * RATE + 137):
    rng = np.random.default_rng(2027)
    return (0.07 * rng.standard_normal((2, size))).astype("f")


def delayed(x, lag):
    return np.pad(x, (lag, 0))[: len(x)]


@pytest.mark.parametrize("size", [0, 1, HOP, 15 * HOP - 1])
def test_bypass_short_segments(size):
    near, playback = pair(size)
    np.testing.assert_array_equal(suppress(near, playback), near)


def test_empty_channel_or_disabled_filter_is_transparent():
    near, playback = pair()
    silence = np.zeros_like(near)
    for ref in (silence, silence + 1e-05):
        np.testing.assert_array_equal(suppress(near, ref), near)
    np.testing.assert_array_equal(suppress(silence, playback), silence)
    np.testing.assert_array_equal(suppress(near, playback, 0.0), near)


@pytest.mark.parametrize("lag", [HOP, HOP + 129, 2 * HOP - 8])
def test_reduces_echo_under_overlap(lag):
    ref, near = pair()
    echo = delayed(ref, lag)
    mixture = echo + near
    target_energy = np.linalg.norm(echo)
    assert np.linalg.norm(suppress(echo, ref)) < 0.5 * target_energy
    result = suppress(mixture, ref)
    assert np.linalg.norm(result - near) < 0.85 * target_energy
    assert np.inner(result, near) > 0.65 * np.inner(near, near)


def test_shared_envelope_with_decorrelated_carriers():
    ref, other = pair()
    time = np.arange(len(ref)) / RATE
    envelope = (0.01 + np.sin(2 * np.pi * 3 * time) ** 4).astype("f")
    echo = other * delayed(envelope, HOP + 130)
    out = suppress(echo, ref * envelope)
    assert np.linalg.norm(out) < 0.8 * np.linalg.norm(echo)


@pytest.mark.parametrize("size", [15 * HOP, 20 * HOP, RATE + 17, RATE * 2])
def test_independent_signal_stays_close(size):
    x, ref = pair(size)
    assert np.linalg.norm(suppress(x, ref) - x) < 0.05 * np.linalg.norm(x)


def test_no_modification_after_playback_tail():
    near, playback = pair()
    playback[RATE:] = 0
    x = near + delayed(playback, HOP)
    y = suppress(x, playback)
    tail = RATE + 6 * HOP
    np.testing.assert_array_equal(x[tail:], y[tail:])
    assert np.linalg.norm(x[:RATE] - y[:RATE]) > 0


def test_shape_finiteness_and_strength_across_non_aligned_boundaries():
    ref, _ = pair()
    x = delayed(ref, HOP)
    original_x = x.copy()
    original_ref = ref.copy()
    full = suppress(x, ref)
    half = suppress(x, ref, 0.5)
    assert full.shape == x.shape and full.dtype == np.float32
    assert np.isfinite(full).all()
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(ref, original_ref)
    np.testing.assert_array_equal(full, suppress(x, ref))
    np.testing.assert_allclose(half, 0.5 * (x + full), atol=1e-07)


def test_reject_bad_inputs_before_bypass():
    x, ref = pair()
    for bad in (x[:, None], x[:-1], np.full_like(x, np.nan)):
        with pytest.raises(ValueError):
            suppress(bad, ref)
        with pytest.raises(ValueError):
            suppress(x, bad)
    for strength in (-0.01, 1.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            suppress(x, ref, strength)
