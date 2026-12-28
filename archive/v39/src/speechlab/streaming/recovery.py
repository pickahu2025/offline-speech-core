from __future__ import annotations

from collections import deque

import numpy as np

from speechlab.core.common import HOP, quantiles


class Agreement:
    def __init__(self):
        self.window = deque(maxlen=6)
        self.best = 0

    def observe(self, boundary, duplex):
        self.window.append(boundary >= 0.70 and duplex >= 0.70)
        self.best = max(self.best, sum(self.window))

    def eligible(self, consensus):
        return self.best >= 4 and max(consensus.speech, consensus.address) >= 0.8


def suffix(frames, count):
    if not 0 < count <= len(frames):
        raise ValueError("Missing or misaligned signal history")
    return np.concatenate(list(frames)[-count:])


def recovered_audio(buffer, count, agreement, consensus):
    if not agreement.eligible(consensus):
        return None
    return suffix(buffer.frames, count)


def clean(audio, history):
    from speechlab.frontend.residual import suppress

    count, remainder = divmod(len(audio), HOP)
    if remainder:
        raise ValueError("Incomplete audio block")
    reference = suffix(history, count)
    if np.max(np.abs(reference)) < 0.002:
        return audio
    return suppress(audio, reference)


def queue_stats(front_ms, waiting_ms):
    if len(front_ms) != len(waiting_ms) or not front_ms:
        raise ValueError("Incomplete latency measurements")
    elapsed = np.add(front_ms, waiting_ms)
    return {
        "queue_ms": quantiles(waiting_ms),
        "front_with_queue_ms": quantiles(elapsed),
        "front_over_50_ms": int(np.count_nonzero(elapsed > 50)),
        "input_blocks": len(front_ms),
    }


def supported(text, route):
    from speechlab.detection.evidence import key
    from speechlab.recognition.ctc import stops, words

    tokens = words(text)
    if len(tokens) != 1 or tokens[0] in {"other", "noise"}:
        return False
    token = key(tokens[0])
    votes = sum(
        key(route.get(label) or "") == token and (route.get(score) or 0) >= 0.60
        for label, score in (
            ("short_word", "short_score"),
            ("command", "p_command"),
            ("intent", "intent_score"),
            ("preview_label", "preview_confidence"),
        )
    )
    if votes >= 2:
        return True
    return (
        not stops(text)
        and route.get("source") == "early_command"
        and key(route.get("preview_label") or "") == token
        and (route.get("preview_confidence") or 0) >= 0.985
    )


def retain_playback(text, route, consensus, agreement, address):
    return (
        address >= 0.6
        and agreement.eligible(consensus)
        and consensus.speech >= 0.9
        and supported(text, route)
    )
