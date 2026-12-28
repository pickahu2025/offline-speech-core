from __future__ import annotations

from dataclasses import dataclass, field


def key(word):
    word = word.strip().casefold()
    return "stop" if word == "стоп" else word


def matches(word, acoustic):
    token = key(word)
    return any(key(candidate) == token for candidate in acoustic)


@dataclass
class Evidence:
    neural: dict[str, float] = field(default_factory=dict)
    partial: dict[str, float] = field(default_factory=dict)
    accepted: dict[str, float] = field(default_factory=dict)
    source: str = ""
    at: float | None = None
    first_candidate: float | None = None
    checked: bool = False

    def observe(self, now, neural, partial, confirm):
        if neural:
            self.neural[key(neural)] = now
            if self.first_candidate is None:
                self.first_candidate = now
        for word in partial:
            self.partial[key(word)] = now
        if not confirm:
            return ([neural] if neural else []) + partial
        out = []
        for word in partial + ([neural] if neural else []):
            token = key(word)
            if (
                min(self.neural.get(token, -10), self.partial.get(token, -10))
                >= now - 0.65
            ):
                out.append(word)
        return list(dict.fromkeys(out))

    def needs_check(self, now):
        return (
            self.at is None
            and not self.checked
            and self.first_candidate is not None
            and now - self.first_candidate >= 0.06 - 1e-6
        )

    def accept(self, words, reason, timestamp, emit):
        if not words:
            return
        seen = {key(word) for word in self.accepted}
        fresh = []
        for word in words:
            token = key(word)
            if token not in seen:
                self.accepted[word] = timestamp
                fresh.append(word)
                seen.add(token)
        if self.at is not None:
            return
        self.at = timestamp
        self.source = reason
        if emit:
            emit(
                {
                    "type": "interrupt",
                    "words": fresh,
                    "time": timestamp,
                    "source": reason,
                }
            )

    def trace(self):
        return {
            "acoustic": self.neural,
            "checked_early": self.checked,
            "partial": self.partial,
            "source": self.source,
            "confirmed": list(self.accepted),
            "issued_s": self.at,
        }
