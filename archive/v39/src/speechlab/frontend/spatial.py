from __future__ import annotations

import numpy as np

from speechlab.frontend.constants import TAPS


def suppress(spectra, history, weights):
    mic = spectra[:4]
    predicted = (np.vstack((spectra[4], history[::-1])) * weights[:, :TAPS].T).sum(0)
    spatial = ((mic[:3] - mic[3]) * weights[:, TAPS:].T).sum(0)
    return mic.mean(0) - spatial - predicted
