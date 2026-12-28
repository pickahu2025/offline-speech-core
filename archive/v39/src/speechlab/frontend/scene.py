from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax

from speechlab.frontend.features import BINS
from speechlab.recognition.router import digest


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


class Scene:
    def __init__(self, path, mode):
        if mode not in {"echo", "motor", "both"}:
            raise ValueError("Invalid spatial model")
        self.fingerprint = digest(path)
        self.mode = mode
        with np.load(path, allow_pickle=False) as data:
            for c in ("near", "motor", "echo"):
                if data[c].shape != (BINS, 13, 13) or not np.isfinite(data[c]).all():
                    raise ValueError("Invalid spatial covariance")
            self.echo = (
                Beam(data["near"], data["echo"], [0.15, 2, 20, 200, 2000])
                if mode != "motor"
                else None
            )
            self.motor = (
                Beam(
                    data["near"][:, :8, :8],
                    data["motor"][:, :8, :8],
                    [0.001, 0.1, 1, 10, 100],
                )
                if mode != "echo"
                else None
            )

    def stream(self):
        return SceneStream(self)


class SceneStream:
    def __init__(self, model):
        self.model = model
        self.last = np.zeros((4, BINS), "F")
        self.reference = np.zeros((5, BINS), "F")

    def push(self, frame, residual):
        self.reference[1:] = self.reference[:-1]
        self.reference[0] = frame[4]
        playback = np.max(abs(self.reference)) > 0.003
        beam = self.model.echo if playback else self.model.motor
        prev, self.last = self.last, frame[:4].copy()
        if beam is None:
            return residual
        stack = (
            np.vstack((frame[:4], prev, self.reference))
            if playback
            else np.vstack((frame[:4], prev))
        )
        return beam.apply(stack)
