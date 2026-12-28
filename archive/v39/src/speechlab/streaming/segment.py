from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from speechlab.core.common import SEC


@dataclass
class Turn:
    start_s: float
    end_s: float
    text: str
    lang: str
    eos_s: float
    text_s: float
    keywords: list[str]
    keyword_s: float | None
    address_score: float | None = None

    human_text: str | None = None

    @property
    def transcript(self):
        return self.text if self.human_text is None else self.human_text

    def live(self):
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "text": self.transcript,
        }


class Segmenter:
    def __init__(self, endpoint_ms=280):
        self.pause = endpoint_ms / 1000
        self.history = deque(maxlen=12)
        self.frames = []
        self.evidence = deque(maxlen=5)
        self.start = self.last = self.opened_at = 0.0
        self.active = False

    def feed(self, audio, prob, now):
        self.history.append(audio)
        self.evidence.append(prob > 0.76)
        if not self.active:
            if sum(self.evidence) < 3:
                return None
            self.start = max(0, now - (len(self.evidence) + 1) * SEC)
            self.active = True
            self.opened_at = now
            self.frames = list(self.history)
            new = np.concatenate(self.frames)
            self.last = now
        else:
            self.frames.append(audio)
            new = audio
        if prob > 0.64:
            self.last = now
        return new

    def complete(self, now):
        return self.active and (
            now - self.last >= self.pause - 1e-6 or now - self.start >= 10.0
        )


def prediction(key, turns, *, address=False, gate=False):
    texts = [turn for turn in turns if turn.text]
    votes = Counter()
    for turn in texts:
        votes[turn.lang] += len(turn.text)
    events = [t for t in turns if t.keywords]
    row = {
        "id": key,
        "text": " ".join(t.text for t in texts),
        "keywords": ";".join(dict.fromkeys(w for t in events for w in t.keywords)),
        "keyword_s": round(min(t.keyword_s for t in events), 5) if events else "",
        "lang": votes.most_common(1)[0][0] if votes else "none",
        "eos_s": round((texts or turns)[-1].eos_s, 5) if turns else "",
        "text_s": round(texts[-1].text_s, 5) if texts else "",
    }
    if address:
        row["addressed"] = (
            "yes"
            if any(
                t.keywords or (t.text and (gate or (t.address_score or 0) >= 0.5))
                for t in turns
            )
            else "no"
        )
    return row
