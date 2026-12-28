from __future__ import annotations

import argparse
import json
from pathlib import Path

from qa.check_timeline import INPUTS, check_split, distribution
from qa.compare_latency import LABELS, pairs
from qa.verify_results import (
    STOP,
    check_latency,
    keyed,
    require,
    sha,
    source,
    stop,
    timestamp,
)


def observations(part, path, labels):
    pred, stats = (
        ("predictions.csv", "metrics.json")
        if part == "dev"
        else ("predictions_x86.csv", "metrics_x86.json")
    )
    with source(path) as get:
        raw = get(pred)
        predictions = keyed(raw, ("keyword_s", "keywords", "text"))
        check_split(predictions, *INPUTS[part][:2])
        metrics = json.loads(get(stats))
    hits = {}
    false = set()
    targets = set()
    for key, p in predictions.items():
        ref = labels[key]
        require(ref["split"] == part, "Wrong split")
        if ref["keyword"] in STOP:
            targets.add(key)
        if not stop(p):
            continue
        if key not in targets:
            false.add(key)
            continue
        require(p["keyword_s"] and ref["speech_end_s"], "Missing stop time")
        hits[key] = timestamp(p["keyword_s"]) - timestamp(ref["speech_end_s"])
    data = metrics["keywords"]["stop"]["latency_after_word_end_s"]
    check_latency(list(hits.values()), data["n"], data["p50"], data["p90"])
    return targets, hits, false, sha(raw)


def summarize(before, after, targets):
    shared = sorted(set(before) & set(after))
    return {
        "targets": len(targets),
        "lost": len(before.keys() - after.keys()),
        "gained": len(after.keys() - before.keys()),
        "both_missed": len(targets - before.keys() - after.keys()),
        "before_negative": sum(t < 0 for t in before.values()),
        "after_negative": sum(t < 0 for t in after.values()),
        "before_ms": distribution(before.values()),
        "after_ms": distribution(after.values()),
        "paired": pairs([(before[k], after[k]) for k in shared]),
    }


def compare(part, baseline, candidate, task):
    raw = (task / f"data/{part}/labels.csv").read_bytes()
    require(sha(raw) == LABELS[part][0], "Unexpected labels")
    labels = keyed(raw, ("keyword", "speech_end_s", "condition", "split"))
    targets, before, fa, old = observations(part, baseline, labels)
    other, after, fb, new = observations(part, candidate, labels)
    require(targets == other, "Different samples")
    echo = {k for k in targets if labels[k]["condition"] == "echo80"}
    return {
        "part": part,
        "baseline_sha256": old,
        "candidate_sha256": new,
        "false_alarms": {
            "before": len(fa),
            "after": len(fb),
            "new": len(fb - fa),
            "removed": len(fa - fb),
        },
        "all": summarize(before, after, targets),
        "echo80": summarize(
            {k: v for k, v in before.items() if k in echo},
            {k: v for k, v in after.items() if k in echo},
            echo,
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=LABELS)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.part, args.baseline, args.candidate, args.task),
            indent=2,
            allow_nan=False,
        )
    )
