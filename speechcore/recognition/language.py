from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from speechcore.recognition.router import digest

WIDTH = 768 * 2 + 34


def features(outputs):
    logp, mid, late = (t[0] for t in outputs)
    frames = np.concatenate((mid, late, np.exp(logp)), axis=-1).astype("f")
    if frames.shape[1] != WIDTH or not len(frames) or not np.isfinite(frames).all():
        raise ValueError("Unexpected GigaAM sequence")
    return frames


class LanguageHead:
    def __init__(self, path: Path):
        self.fingerprint = digest(path)
        shapes = {
            "mean": (WIDTH,),
            "scale": (WIDTH,),
            "projection": (WIDTH, 64),
            "bias": (64,),
            "attention": (64,),
            "out": (128,),
            "intercept": (1,),
        }
        with np.load(path, allow_pickle=False) as data:
            for name, shape in shapes.items():
                v = data[name]
                if v.shape != shape or not np.isfinite(v).all():
                    raise ValueError(f"Invalid language weights: {name}")
                setattr(self, name, v.astype("f"))
        if (self.scale <= 0).any():
            raise ValueError("Invalid normalization")

    def __call__(self, outputs):
        x = np.clip((features(outputs) - self.mean) / self.scale, -5, 5)
        h = np.tanh(x @ self.projection + self.bias)
        weights = softmax(h @ self.attention)
        mean = weights @ h
        std = np.sqrt(weights @ ((h - mean) ** 2) + 1e-5)
        return float(expit(np.concatenate((mean, std)) @ self.out + self.intercept[0]))
