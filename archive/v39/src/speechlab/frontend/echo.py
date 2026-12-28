import numpy as np

from speechlab.frontend.features import BINS


class ResidualEcho:
    def __init__(self):
        self.cross = np.zeros(BINS, dtype=np.complex64)
        self.power = np.zeros(BINS, dtype=np.float32)
        self.residual = np.zeros(BINS, dtype=np.float32)

    def filter(self, residual, reference):
        self.power *= 0.83
        self.power += 0.17 * abs(reference) ** 2
        self.cross *= 0.83
        self.cross += 0.17 * reference.conj() * residual
        self.residual *= 0.83
        self.residual += 0.17 * abs(residual) ** 2
        if self.power.max() < 1e-5:
            return residual
        coherence = abs(self.cross) ** 2 / (
            (self.power + 1e-4) * (self.residual + 1e-6)
        )
        coherence = np.clip(coherence, 0, 1)
        estimate = self.cross / (self.power + 1e-4)
        estimate /= np.maximum(1, abs(estimate) / 0.6)
        return (residual - 0.75 * coherence * estimate * reference) * (
            1 - 0.55 * coherence
        )


class PlaybackGuard:
    def __init__(self):
        from collections import deque

        from speechlab.frontend.features import POOL

        self.filters = POOL[:, 3:25].copy()
        self.history = np.zeros((6, 22), "f")
        self.recent = deque(maxlen=540)
        self.index = 0

    def update(self, spectra):
        power = (np.abs(spectra) ** 2) @ self.filters
        self.history[self.index] = power[-1]
        self.index = (self.index + 1) % len(self.history)
        reference = self.history.max(0)
        ratio = (power[:4].mean(0) + 1e-8) / (reference + 0.003)
        strongest = np.partition(ratio, -3)[-3:]
        excess = np.prod(strongest) > 10**1.5
        self.recent.append((reference.max() > 0.02, excess))

    def reject(self, now, start, end, address):
        skip = max(0, round((now - end) / 0.02))
        count = max(0, round((end - start) / 0.02))
        first = len(self.recent) - skip - count
        if first < 0 or count == 0:
            return False
        frames = list(self.recent)[first : first + count]
        playback, independent = map(sum, zip(*frames, strict=True))
        if playback < 0.3 * count:
            return False
        if count <= 45 and address >= 0.90:
            return False
        return independent < max(3, round(0.016 * count))


class PriorEcho(ResidualEcho):
    def __init__(self):
        super().__init__()
        self.observed = 0

    def filter(self, residual, reference):
        excitation = np.abs(reference) ** 2
        if excitation.max() < 1e-5:
            self.observed = max(0, self.observed - 1)
            self.cross *= 0.83
            self.power *= 0.83
            self.residual *= 0.83
            return residual

        result = residual
        if self.observed >= 4:
            transfer = self.cross / (self.power + 1e-4)
            transfer /= np.maximum(1, abs(transfer) / 0.6)
            coherence = abs(self.cross) ** 2 / (
                (self.power + 1e-4) * (self.residual + 1e-6)
            )
            predicted = transfer * reference
            ratio = np.minimum(
                1, 4 * (abs(predicted) ** 2 + 1e-7) / (abs(residual) ** 2 + 1e-7)
            )
            weight = np.clip(coherence, 0, 1) * ratio
            aligned = (predicted.conj() * residual).real
            weight *= np.clip(aligned / (abs(predicted) ** 2 + 1e-7), 0, 1)
            candidate = (residual - 0.75 * weight * predicted) * (1 - 0.35 * weight)
            result = np.where(abs(candidate) <= abs(residual), candidate, residual)
        self.observed = min(8, self.observed + 1)
        self.power *= 0.83
        self.power += 0.17 * excitation
        self.cross *= 0.83
        self.cross += 0.17 * reference.conj() * residual
        self.residual *= 0.83
        self.residual += 0.17 * abs(residual) ** 2
        return result
