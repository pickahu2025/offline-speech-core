import numpy as np

from speechlab.frontend.echo import ResidualEcho
from speechlab.frontend.features import BINS


def test_empty_echo_does_not_change_audio():
    e = ResidualEcho()
    x = np.full(BINS, 0.2 + 0.3j, "F")
    np.testing.assert_array_equal(e.filter(x, np.zeros_like(x)), x)


def test_coherent_residual_and_state_reset():
    x = np.full(BINS, 0.4 + 0.2j, "F")
    before = x.copy()
    e = ResidualEcho()
    for _ in range(10):
        y = e.filter(x, 2 * x)
    assert np.linalg.norm(y) < 0.3 * np.linalg.norm(x)
    np.testing.assert_array_equal(x, before)
    assert not ResidualEcho().cross.any()
