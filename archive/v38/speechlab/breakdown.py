from __future__ import annotations

from dataclasses import asdict, dataclass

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


@dataclass
class ErrorCounts:
    words: int = 0
    replacements: int = 0
    deletions: int = 0
    insertions: int = 0
    silent_files: int = 0
    silent_words: int = 0

    def add(self, reference, counts, empty):
        s, d, i = counts
        self.words += len(reference)
        self.replacements += s
        self.deletions += d
        self.insertions += i
        if empty:
            self.silent_files += 1
            self.silent_words += len(reference)

    def summary(self, group):
        errors = self.replacements + self.deletions + self.insertions
        result = dict(asdict(self), errors=errors)
        if group in LIMITS:
            maximum = self.words * round(100 * LIMITS[group]) // 100
            result.update(maximum=maximum, excess=max(errors - maximum, 0))
        return result


def voice_summary(task, prompts, transcripts):
    import hashlib
    import runpy

    from .scoring import HASHES

    if set(prompts) != set(transcripts):
        raise ValueError("Unexpected transcript IDs")
    path = task / "metrics.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[path.name]:
        raise ValueError("Unexpected scorer")
    functions = runpy.run_path(str(path))
    norm, edits = functions["norm"], functions["edits"]
    stats = {
        language: {"files": 0, "words": 0, "errors": 0, "exact": 0}
        for language in ("ru", "en")
    }
    errors = {}
    for key, (language, row) in prompts.items():
        ref = norm(row["text"], language)
        hyp = norm(transcripts[key], language)
        count = edits(ref, hyp)
        stats[language]["files"] += 1
        stats[language]["words"] += len(ref)
        stats[language]["errors"] += count
        stats[language]["exact"] += int(not count)
        if count:
            errors[key] = count
    total = sum(entry["words"] for entry in stats.values())
    return {
        "by_language": stats,
        "words": total,
        "errors": sum(errors.values()),
        "wer": sum(errors.values()) / total,
        "by_clip": errors,
    }
