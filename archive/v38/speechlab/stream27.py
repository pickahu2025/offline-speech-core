"""Dual-view online sentence decoding with conservative fallback."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from .bilingual import STREAM_EN, ctc
from .common import HOP, RATE
from .opening22 import reserved
from .recognition import stops, words
from .router import digest

FILES = {
    "model.int8.onnx": "bf402c371a293707e90413c5df85484c8bc3aaa7081289c0007aab5ee8ac8e22",
    "tokens.txt": "618dc110fc2213886b52e063ff42329bbdf37a266ca7705184090fa5f39f3131",
}
PADDING = np.zeros(6400, "f")
DELAY = 5 * HOP


def english_model(folder):
    import sherpa_onnx as sherpa

    for key, expected in FILES.items():
        p = folder / STREAM_EN / key
        if not p.is_file() or p.is_symlink() or digest(p) != expected:
            raise ValueError(
                "Use fetch_stream_en.py to prepare the English streaming model"
            )
    return ctc(sherpa.OnlineRecognizer, folder / STREAM_EN, 1)


def send(model, stream, audio, *, last=False):
    if len(audio):
        stream.accept_waveform(RATE, audio)
    if last:
        stream.accept_waveform(RATE, PADDING)
        stream.input_finished()
    while model.is_ready(stream):
        model.decode_stream(stream)
        if not last:
            break
    if last:
        return model.get_result(stream).strip()
    return None


def agree(left, right):
    tokens = words(left)
    return (
        len(tokens) >= 2
        and all(t.strip("'") for t in tokens)
        and tokens == words(right)
        and not reserved(left)
        and not reserved(right)
    )


class StreamingFinal:
    def __init__(self, asr, english):
        self.models = {"ru": asr.online["ru"], "en": english}
        self.counts = Counter()
        self.reset()

    def reset(self):
        self.streams = {}
        self.prefix = []
        self.pending = None
        self.last_size = 0
        self.stats = {"status": "short", "feed_s": 0.0, "prefix_samples": 0}
        self.blocked = False

    def observe(self, seg, buffer, evidence):
        if self.blocked or not seg.active:
            return
        if evidence.neural or evidence.partial or evidence.accepted:
            self.blocked = True
            self.stats["status"] = "command"
            return
        start = time.perf_counter()
        if not self.streams:
            if seg.last - seg.start < 1.12 or not buffer.long or not buffer.confirmed:
                return
            selected = buffer.select(
                seg.frames, evidence, seg.last - seg.start, detached=True
            )
            if selected is None or len(selected) <= DELAY:
                return
            self.streams = {k: m.create_stream() for k, m in self.models.items()}
            self.primary = self.models["en"].create_stream()
            main = np.concatenate(seg.frames)
            self.stats["status"] = "tracking"
            self.counts["started"] += 1
        else:
            if len(seg.frames) != self.last_size + 1:
                self.blocked = True
                self.stats["status"] = "discontinuous"
                return
            main = seg.frames[-1]
            selected = np.concatenate((self.pending, buffer.frames[-1]))
        self.last_size = len(seg.frames)
        self.pending = selected[-DELAY:].copy()
        stable = selected[:-DELAY]
        self.prefix.append(stable.copy())
        self.stats["prefix_samples"] += len(stable)
        send(self.models["en"], self.primary, main)
        for k, model in self.models.items():
            send(model, self.streams[k], stable)
        self.stats["feed_s"] += time.perf_counter() - start

    def choose(self, asr, audio, acoustic, phrase, english):
        if self.blocked or not self.streams:
            return None
        if (
            acoustic
            or phrase != "other"
            or len(audio) < 1.85 * RATE
            or stops(asr.partial.get("ru", ""))
        ):
            self.stats["status"] = "protected"
            return None
        if 0.25 < english < 0.75:
            self.stats["status"] = "language"
            return None
        n = self.stats["prefix_samples"]
        if not np.array_equal(audio[:n], np.concatenate(self.prefix)):
            self.stats["status"] = "different_audio"
            self.counts["different_audio"] += 1
            return None
        lang = "en" if english >= 0.75 else "ru"
        model = self.models[lang]
        start = time.perf_counter()
        primary = self.primary if lang == "en" else asr.streams["ru"]
        left = send(model, primary, (), last=True)
        right = send(model, self.streams[lang], audio[n:], last=True)
        accepted = agree(left, right)
        status = "used" if accepted else "disagree"
        self.stats.update(
            status=status,
            lang=lang,
            primary=left,
            secondary=right,
            flush_s=time.perf_counter() - start,
            tail_samples=len(audio) - n,
        )
        self.counts[f"{status}_{lang}"] += 1
        return (right, lang) if accepted else None
