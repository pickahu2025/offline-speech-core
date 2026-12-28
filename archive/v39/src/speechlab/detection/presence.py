from __future__ import annotations

import numpy as np

from speechlab.recognition.router import digest
from speechlab.runtime.offline import session

SHA = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


class Presence:
    def __init__(self, path):
        self.fingerprint = digest(path)
        if self.fingerprint != SHA:
            raise ValueError("Unexpected speech detector")
        self.engine = session(path, 1)

    def probabilities(self, audio):
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim == 1:
            x = x[None]
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected finite non-empty audio")
        count = x.shape[0]
        state = np.zeros((2, count, 128), dtype=np.float32)
        x = np.pad(x, ((0, 0), (64, (-x.shape[1]) % 512)))
        rate = np.array(16000, dtype=np.int64)
        output = []
        for i in range(0, x.shape[1] - 64, 512):
            y, state = self.engine.run(
                None,
                {
                    "input": np.ascontiguousarray(x[:, i : i + 576]),
                    "state": state,
                    "sr": rate,
                },
            )
            output.append(y[:, 0])
        return np.stack(output, axis=1)


def evidence(values):
    series = np.asarray(values, dtype=np.float32)
    if (
        series.ndim != 1
        or not series.size
        or not np.isfinite(series).all()
        or series.min() < 0
        or series.max() > 1
    ):
        raise ValueError("Invalid voice probabilities")
    return float(series.max()), int(np.count_nonzero(series >= 0.5))


def classify(peak, voiced, address, confidence, count, original, mode):
    if mode == "off":
        return "keep"
    if mode == "peak":
        return "suppress" if peak < 0.5 else "keep"
    if mode not in {"soft", "joint", "strict", "compact", "density", "steady"}:
        raise ValueError("Unknown verification mode")
    if peak < 0.1 or (peak < 0.5 and address < 0.9):
        return "suppress"
    if mode != "soft" and address < 0.6 and peak < 0.98 and confidence < -0.5:
        return "suppress"
    if mode == "strict" and peak < 0.9 and address < 0.8:
        return "suppress"
    if original:
        budget = 4 * count
        if mode == "compact":
            budget = max(18, 6 * count)
        floor = 0.95
        if mode in {"density", "steady"}:
            floor = 0.8
            budget = 6 * count
            if mode == "steady" and confidence > -0.07:
                return "restore"
        if peak < floor or voiced < budget or (mode == "strict" and original < 2):
            return "restore"
    return "keep"


def verify(detector, mode, audio, text, lang, route, address, accepted):
    from speechlab.recognition.ctc import stops, words

    if not text or stops(text) or accepted:
        return text, lang, {"action": "bypass"}
    peak, voiced = evidence(detector.probabilities(audio)[0])
    original = (
        route.get("base_ru", "")
        if route.get("source") == "adapted_ctc" and lang == "ru"
        else ""
    )
    if stops(original):
        original = ""
    action = classify(
        peak,
        voiced,
        address,
        route.get("confidence", 0.0),
        len(words(text)),
        len(words(original)),
        mode,
    )
    stats = {"action": action, "peak": peak, "voiced": voiced}
    if action == "suppress":
        return "", "none", stats
    if action == "restore":
        return original, "ru", stats
    return text, lang, stats
