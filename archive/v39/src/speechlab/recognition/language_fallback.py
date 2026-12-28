"""Estimate language independently from the decision to expose a transcript."""

import math


def fallback(row, trace):
    if row["text"] or row["lang"] != "none":
        return row
    estimates = []
    for segment in trace:
        if segment.get("discarded") not in {"playback", "presence"}:
            continue
        p = segment.get("route", {}).get("original_en")
        if p is None:
            continue
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid language probability")
        estimates.append(p)
    if not estimates:
        return row
    return {**row, "lang": "en" if sum(estimates) >= 0.5 * len(estimates) else "ru"}
