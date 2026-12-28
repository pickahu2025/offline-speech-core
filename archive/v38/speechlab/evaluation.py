from __future__ import annotations

import hashlib
import runpy
from collections import Counter, defaultdict

from .scoring import HASHES


def breakdown(task, labels, predictions):
    path = task / "metrics.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES["metrics.py"]:
        raise ValueError("Unexpected scorer")
    metrics = runpy.run_path(str(path))
    return group_errors(labels, predictions, metrics["norm"], metrics["edits"])


def group_errors(labels, predictions, norm, edits):
    by_id = {r["id"]: r for r in predictions}
    if (
        len(by_id) != len(labels)
        or len(predictions) != len(labels)
        or set(by_id) != {r["id"] for r in labels}
    ):
        raise ValueError("Unpaired inputs")
    counts = defaultdict(Counter)
    for label in labels:
        kind = label["kind"]
        if kind not in {"sentence", "command"}:
            continue
        pred = by_id[label["id"]]
        lang = label["lang"]
        ref = norm(label["text"], lang)
        hyp = norm(pred["text"], lang)
        errors = edits(ref, hyp)
        outcome = "empty" if not hyp else ("same" if pred["lang"] == lang else "other")
        for group in (lang, f"{lang}/{kind}", f"{lang}/{kind}/{outcome}"):
            counts[group].update(
                items=1, words=len(ref), errors=errors, exact=int(not errors)
            )
    return dict(counts)
