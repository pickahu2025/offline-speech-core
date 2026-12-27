from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax


class Beam:
    def __init__(self, near, noise, levels):
        n = near.shape[-1]
        jitter = 1e-4 * (near + noise).trace(axis1=1, axis2=2).real + 1e-9
        regularizer = jitter[:, None, None] * np.eye(n)
        total = near + noise + regularizer
        eigen = [eigh(a, b) for a, b in zip(near, total, strict=True)]
        speech = np.clip(np.stack([x[0] for x in eigen]), 0, 1)
        transform = np.stack([x[1] for x in eigen])
        ratio = np.array(levels)[:, None, None]
        scale = speech + (1 - speech) * ratio
        self.analysis = transform.astype("F")
        self.precision = (1 / scale).astype("f")
        self.offset = -np.log(scale).sum(-1).astype("f")
        target = near[:, :, :4].mean(2)
        self.synthesis = np.einsum("fji,fj->fi", transform.conj(), target).astype("F")

    def apply(self, frames):
        y = np.einsum("cf,fci->fi", frames, self.analysis)
        energy = np.einsum("fi,kfi->kf", abs(y) ** 2, self.precision)
        score = self.offset - y.shape[-1] * np.log(energy + 1.0e-6)
        pooled = np.pad(score, ((0, 0), (1, 1)), mode="edge")
        weights = softmax((pooled[:, :-2] + 2 * score + pooled[:, 2:]) / 6, axis=0)
        gain = np.einsum("kf,kfi->fi", weights, self.precision)
        return np.einsum("fi,fi,fi->f", gain, y, self.synthesis)
