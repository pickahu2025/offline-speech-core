from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax

from speechlab.recognition.ctc import ALPHABET, RussianCTC, stops, words
from speechlab.recognition.router import digest

BLANK = len(ALPHABET)


def beam_search(logits, width):
    if width < 1 or logits.ndim != 2 or logits.shape[1] != BLANK + 1:
        raise ValueError("Invalid beam parameters")
    beam = {"": (1.0, 0.0)}
    for scores in softmax(logits, axis=1):
        choices = np.argpartition(scores, -6)[-6:]
        candidates = [
            (ALPHABET[i], float(scores[i]))
            for i in choices
            if i != BLANK and scores[i] > 0.0001
        ]
        new = defaultdict(lambda: [0.0, 0.0])
        for prefix, (silent, last) in beam.items():
            total = silent + last
            new[prefix][0] += total * float(scores[BLANK])
            for c, weight in candidates:
                if prefix.endswith(c):
                    new[prefix][1] += last * weight
                    if silent:
                        new[prefix + c][1] += silent * weight
                else:
                    new[prefix + c][1] += total * weight
        order = sorted(new, key=lambda k: sum(new[k]), reverse=True)[:width]
        norm = sum(new[order[0]])
        beam = {k: (new[k][0] / norm, new[k][1] / norm) for k in order}
    return next(iter(beam)).strip()


class RussianAdapter:
    def __init__(self, path: Path, encoder_hash):
        self.fingerprint = digest(path)
        with np.load(path, allow_pickle=False) as data:
            if (
                str(data["alphabet"]) != ALPHABET
                or str(data["encoder"]) != encoder_hash
            ):
                raise ValueError("Wrong encoder or Russian alphabet")
            for key, shape in (
                ("center", (1536,)),
                ("scale", (1536,)),
                ("w1", (1536, 96)),
                ("b1", (96,)),
                ("w2", (96, 34)),
                ("b2", (34,)),
            ):
                value = data[key]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Bad Russian adapter")
                setattr(self, key, np.ascontiguousarray(value, dtype="f"))
        if self.scale.min() <= 0:
            raise ValueError("Invalid feature scale")

    def correction(self, features):
        x = np.clip((features - self.center) / self.scale, -6, 6)
        hidden = np.tanh(x @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2

    def decode(self, outputs, strength, penalty, beam):
        base, mid, late = outputs
        scores = base[0].copy()
        if strength:
            scores += strength * self.correction(
                np.concatenate((mid[0], late[0]), axis=-1)
            )
        scores[:, BLANK] -= penalty
        if beam > 1:
            return beam_search(scores, beam)
        return RussianCTC.decode(scores)[0]


def use_correction(original, candidate, acoustic):
    return bool(
        candidate
        and candidate != original
        and words(candidate)
        and not acoustic
        and not stops(original)
        and not stops(candidate)
    )


def prefer_russian(text, confidence, english):
    return bool(
        stops(text)
        or (english < 0.25 and confidence >= -0.30 and len(words(text)) >= 2)
    )


def close_hypothesis(original, candidate):
    from speechlab.core.alignment import alignment

    tokens = words(original)
    if len(tokens) < 3:
        return False
    source = " ".join(tokens)
    target = " ".join(words(candidate))
    if 5 * abs(len(source) - len(target)) > len(source):
        return False
    return 5 * sum(alignment(source, target)) <= len(source)
