import numpy as np

from .common import HOP

PAST = 24
AFTER = 16
STEP = 4
BINS = (2, 6, 12, 22, 40, 70, 115, 161)
WINDOW = np.hanning(HOP).astype("f")


def descriptors(raw):
    x = raw.reshape(-1, HOP, 5)
    z = np.fft.rfft(x * WINDOW[None, :, None], axis=1)
    raw_power = (abs(z[:, :, :4]) ** 2).mean(-1)
    common = abs(z[:, :, :4].mean(-1)) ** 2
    energy = np.stack([raw_power, common, abs(z[:, :, 4]) ** 2], axis=1)
    return np.add.reduceat(energy, BINS[:-1], axis=2).astype("f")


def features(d, cut):
    if not 0 < cut <= len(d) - AFTER:
        raise ValueError("Insufficient onset history")
    prior = d[max(0, cut - PAST) : cut]
    if len(prior) < PAST:
        prior = np.pad(prior, ((PAST - len(prior), 0), (0, 0), (0, 0)), mode="reflect")
    local = np.concatenate((prior, d[cut : cut + AFTER]))
    avg = local.reshape(-1, STEP, 3, len(BINS) - 1).mean(1)
    p = np.log(avg + 1e-7)
    levels = p[:, 0]
    coherence = p[:, 1] - levels
    contrast = levels - levels.mean(0)
    return np.concatenate([levels, contrast, coherence, p[:, 2]], axis=1).ravel()
