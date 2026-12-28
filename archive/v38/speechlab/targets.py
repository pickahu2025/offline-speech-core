from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .parakeet import BLANK


class Vocabulary:
    def __init__(self, path):
        self.by_first = defaultdict(list)
        for k, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            piece, index = line.rsplit(" ", 1)
            if int(index) != k:
                raise ValueError("Unordered token table")
            piece = piece.lower().replace("▁", " ")
            if k not in (0, BLANK) and re.fullmatch("[a-z ']+", piece):
                self.by_first[piece[0]].append((k, piece))

    def targets(self, text, logp):
        value = " " + " ".join(re.findall("[a-z']+", text.lower()))
        if not value.strip():
            return []
        n = len(value)
        edges = [(j, j, BLANK) for j in range(n + 1)]
        for start, ch in enumerate(value):
            for token, piece in self.by_first[ch]:
                if value.startswith(piece, start):
                    edges.append((start, start + len(piece), token))
        ins = defaultdict(list)
        for index, (_, end, _) in enumerate(edges):
            ins[end].append(index)
        choices = []
        for i, (start, _, tok) in enumerate(edges):
            choices.append([i] + [j for j in ins[start] if edges[j][2] != tok])
        width = max(map(len, choices))
        prev = np.full((len(edges), width), -1, dtype=np.int32)
        for i, c in enumerate(choices):
            prev[i, : len(c)] = c
        scores = np.full(len(edges) + 1, -np.inf)
        scores[0] = 0
        tokens = np.array([tok for _, _, tok in edges])
        indices = np.arange(len(edges))
        history = []
        for frame in logp:
            parent = prev[indices, np.argmax(scores[prev], axis=1)]
            history.append(parent)
            scores[:-1] = scores[parent] + frame[tokens]
        state = max(ins[n], key=lambda j: scores[j])
        if not np.isfinite(scores[state]):
            return []
        out = []
        for parent in reversed(history):
            old = parent[state]
            if old != state and tokens[state] != BLANK:
                out.append(int(tokens[state]))
            state = old
        return out[::-1]
