from __future__ import annotations

LIMITS = {"ru": 0.10, "en_accented": 0.25, "ru/teen": 0.15, "en_children": 0.20}


def alignment(reference, hypothesis):
    prev = [(i, 0, 0, i) for i in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, 1):
        cur = [(i, 0, i, 0)]
        for j, observed in enumerate(hypothesis, 1):
            n, s, d, ins = prev[j - 1]
            mismatch = int(expected != observed)
            substitution = (n + mismatch, s + mismatch, d, ins)
            n, s, d, ins = prev[j]
            deletion = (n + 1, s, d + 1, ins)
            n, s, d, ins = cur[-1]
            insertion = (n + 1, s, d, ins + 1)
            cur.append(min(substitution, deletion, insertion, key=lambda item: item[0]))
        prev = cur
    return prev[-1][1:]
