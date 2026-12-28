from __future__ import annotations

from collections import Counter, defaultdict

from .recognition import STOP, stops


def summarize_events(labels, predictions, events):
    rows = {row["id"]: row for row in predictions}
    if (
        len(rows) != len(predictions)
        or set(rows) != set(events)
        or set(rows) != {r["id"] for r in labels}
    ):
        raise ValueError("Mismatched event, prediction or reference IDs")
    sources = defaultdict(Counter)
    language = defaultdict(Counter)
    totals = Counter()
    for ref in labels:
        key = ref["id"]
        pred = rows[key]
        parts = events[key]
        if ref["kind"] in ("sentence", "command", "echo_only", "background_only"):
            expected = ref["lang"] if ref["lang"] in ("ru", "en") else "none"
            language[expected][pred["lang"]] += 1
        actual = ref["keyword"] in STOP
        reaction = bool(stops(pred.get("keywords") or pred["text"]))
        evidence = any(segment.get("acoustic") for segment in parts)
        issued = [segment for segment in parts if segment["issued_s"] is not None]
        totals["positive" if actual else "negative"] += 1
        if evidence:
            totals["neural_positive" if actual else "neural_negative"] += 1
            if not reaction:
                totals["discarded_positive" if actual else "discarded_negative"] += 1
        if reaction:
            source = (
                min(issued, key=lambda item: item["issued_s"])["source"]
                if issued
                else "text_only"
            )
            category = "hits" if actual else "false_alarms"
            sources[source][category] += 1
            totals[category] += 1
        elif actual:
            totals["misses"] += 1
    return {
        "by_first_trigger": dict(sources),
        "clips": dict(totals),
        "language_truth_to_prediction": dict(language),
    }


def timing_groups(labels, predictions):
    from .common import quantiles

    groups = defaultdict(list)
    paired = {row["id"]: row for row in predictions}
    if (
        len(paired) != len(predictions)
        or len(labels) != len(paired)
        or set(paired) != {row["id"] for row in labels}
    ):
        raise ValueError("Unpaired timing inputs")
    for r in labels:
        if r["addressed"] != "yes" or not r["speech_end_s"]:
            continue
        p = paired[r["id"]]
        for group in ("all", "kind/" + r["kind"], "condition/" + r["condition"]):
            groups[group].append((float(r["speech_end_s"]), p))
    output = {}
    for group, items in groups.items():
        times = {}
        for field in ("eos_s", "text_s"):
            delays = [float(p[field]) - end for end, p in items if p[field] != ""]
            times[field] = {
                "n": len(delays),
                "missing": len(items) - len(delays),
                "over_target": sum(
                    x > (0.6 if field == "eos_s" else 0.4) for x in delays
                ),
                **(quantiles(delays) if delays else {}),
            }
        output[group] = times
    return output


def timing_budget(labels, predictions, events):
    from .common import quantiles

    rows = {p["id"]: p for p in predictions}
    eligible = empty = multiple = 0
    before = []
    after = []
    for r in labels:
        if r["addressed"] != "yes" or not r["speech_end_s"]:
            continue
        eligible += 1
        key = r["id"]
        p = rows[key]
        if not p["text_s"] or not p["eos_s"]:
            empty += 1
            continue
        if sum("lang" in part for part in events[key]) != 1:
            multiple += 1
            continue
        eos = float(p["eos_s"])
        complete = float(p["text_s"])
        if complete < eos:
            raise ValueError(f"Text before endpoint on a single turn: {key}")
        before.append(eos - float(r["speech_end_s"]))
        after.append(complete - eos)
    late_before = sum(x > 0.4 for x in before)
    late_after = sum(
        x <= 0.4 and x + y > 0.4 for x, y in zip(before, after, strict=True)
    )
    return {
        "eligible": eligible,
        "empty": empty,
        "ambiguous": multiple,
        "n": len(before),
        "endpoint_over_400ms": late_before,
        "finalization_over_remaining": late_after,
        "within_400ms": len(before) - late_before - late_after,
        "endpoint_s": quantiles(before) if before else {},
        "finalization_s": quantiles(after) if after else {},
    }
