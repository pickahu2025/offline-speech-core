from __future__ import annotations

import numpy as np

from .common import HOP
from .features import BINS, spectrum
from .frontend import TAPS


def calibrate(folder):
    import soundfile as sf

    cov = np.zeros((BINS, TAPS + 4, TAPS + 4), np.complex128)
    paths = sorted(folder.glob("rec_v*.wav"))
    if not paths:
        raise ValueError("Missing robot calibration recordings")
    for path in paths:
        x, sr = sf.read(path, dtype="float32")
        if sr != 16000 or x.shape[1] != 6:
            raise ValueError("Invalid microphone input")
        z = spectrum(np.pad(x[:, 1:], ((HOP, 0), (0, 0))))
        ref = np.pad(z[:, 4], ((TAPS - 1, 0), (0, 0)))
        history = np.lib.stride_tricks.sliding_window_view(ref, TAPS, axis=0)[..., ::-1]
        a = np.concatenate(
            (
                history,
                (z[:, :3] - z[:, 3:4]).transpose(0, 2, 1),
                z[:, :4].mean(1)[..., None],
            ),
            axis=2,
        ).transpose(1, 0, 2)
        r = a.conj().transpose(0, 2, 1) @ a
        cov += r / (r[:, -1, -1].real[:, None, None] + 1.0)
    reg = np.array([0.0008] * TAPS + [0.001] * 3)
    matrix = cov[:, :-1, :-1] + (cov[:, -1, -1].real[:, None, None] + 1e-5) * np.diag(
        reg
    )
    return np.linalg.solve(matrix, cov[:, :-1, -1:]).squeeze(-1).astype("F")


def suppress(spectra, history, weights):
    mic = spectra[:4]
    predicted = (np.vstack((spectra[4], history[::-1])) * weights[:, :TAPS].T).sum(0)
    spatial = ((mic[:3] - mic[3]) * weights[:, TAPS:].T).sum(0)
    return mic.mean(0) - spatial - predicted
