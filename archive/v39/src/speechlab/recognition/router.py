from __future__ import annotations

import hashlib

import numpy as np
from scipy.special import softmax

from speechlab.core.common import RATE
from speechlab.recognition.ctc import RussianCTC

GRAPH = "giga_features.onnx"
LABELS = ("other", "да", "нет", "стой", "хватит", "yes", "no", "stop")
KWS = {"стой", "хватит", "stop"}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def summarize(outputs):
    logp, mid, late = (x[0] for x in outputs)
    vec = np.concatenate(
        [mid.mean(0), mid.std(0), late.mean(0), late.max(0), np.exp(logp.max(0))]
    )
    if not np.isfinite(vec).all():
        raise ValueError("Non-finite encoder output")
    return vec


class Router:
    def __init__(self, models):
        self.fingerprint = digest(models / "router.npz")
        self.adapter = None
        self.language_head = None
        self.short_language = False
        self.encoder = RussianCTC(models / GRAPH)
        with np.load(models / "router.npz", allow_pickle=False) as state:
            self.mean = state["mean"]
            self.scale = state["scale"]
            self.lid = state["lid"]
            self.command = state["command"]
            if tuple(state["labels"]) != LABELS:
                raise ValueError("Unexpected command order")

    def predict(self, audio):
        prepared = getattr(self, "prepared", None)
        if prepared is not None and prepared[0] is audio:
            self.used_prefill = True
            outputs = (
                prepared[1]
                if prepared[1] is not None
                else self.encoder.infer(prepared[2])
            )
        else:
            outputs = self.encoder.infer(audio)
        self.intent = (
            self.intents(outputs)
            if getattr(self, "intents", None)
            and 0.30 * RATE <= len(audio) <= 1.85 * RATE
            else None
        )
        vector = summarize(outputs)
        self.short_vote = self.short(vector) if getattr(self, "short", None) else None
        x = np.append(np.clip((vector - self.mean) / self.scale, -6, 6), 1).astype("f")
        p_en = float(softmax(x @ self.lid)[1])
        self.original_en = p_en
        self.frame_en = None
        if self.language_head is not None and (
            not self.short_language or len(audio) < 1.6 * RATE
        ):
            self.frame_en = self.language_head(outputs)
            p_en = 0.35 * p_en + 0.65 * self.frame_en
        scores = softmax(x @ self.command)
        i = int(scores.argmax())
        text, confidence = self.encoder.decode(outputs[0][0])
        if getattr(self, "adapter", None) is not None:
            self.refined = self.adapter.decode(
                outputs,
                0 if self.ru_mode == "penalty" else 0.5,
                1.0 if self.ru_mode in {"boost", "guarded"} else 0.5,
                6 if self.ru_mode == "beam" else 1,
            )
        return text, confidence, p_en, LABELS[i], float(scores[i])
