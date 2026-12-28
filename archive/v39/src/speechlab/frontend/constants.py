from __future__ import annotations

import numpy as np

from speechlab.core.common import HOP, RATE

WINDOW = np.sin(np.pi * (np.arange(2 * HOP) + 0.5) / (2 * HOP)).astype(np.float32)
FREQ = np.fft.rfftfreq(2 * HOP, 1 / RATE)
EQ = np.interp(
    FREQ, [0, 75, 150, 500, 2500, 5000, 8000], [0, 0.06, 0.88, 1, 1.35, 1, 0.5]
).astype("f")
BANDS = np.array([4, 10, 18, 30, 46, 68, 100, 145, 210])
TAPS = 5
