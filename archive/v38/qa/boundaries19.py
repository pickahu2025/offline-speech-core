"""Associate recognition losses with observed time ranges on dev without modifying predictions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from speechlab.common import save_json
from speechlab.router import digest
from qa import compare_dev as dev
from qa.decision19 import HERE, read


def category(start, end, regions):
    if not regions:
        return "missing"
    if min(a for a, _ in regions) > start + 0.20 + 1e-8:
        return "late"
    if max(b for _, b in regions) < end - 0.10 - 1e-8:
        return "early"
    if len(regions) > 1:
        return "multiple"
    return "other"


def calculate(task, root, events):
    labels, scorer = dev.reference(task)
    dev.require(
        digest(events)
        == read(root / "linear/pairs.json")["control"]["sha256"]["events.json"],
        "Unpaired event log",
    )
    pred = dev.keyed((root / "control/predictions.csv").read_bytes(), ("text", "lang"))
    dev.check_split(pred, 214, dev.DEV)
    log = read(events)
    dev.require(log.keys() == pred.keys(), "Different IDs")
    result = {}
    for key in sorted(pred):
        r = labels[key]
        if r["kind"] not in dev.SPOKEN:
            continue
        x = pred[key]
        ref = scorer["norm"](r["text"], r["lang"])
        hyp = scorer["norm"](x["text"], r["lang"])
        regions = [(e["start_s"], e["end_s"]) for e in log[key] if e.get("human_text")]
        tag = category(float(r["speech_start_s"]), float(r["speech_end_s"]), regions)
        errors = scorer["edits"](ref, hyp)
        for group in ("all", r["condition"], r["lang"]):
            result.setdefault(group, {}).setdefault(tag, Counter()).update(
                n=1,
                words=len(ref),
                errors=errors,
                wrong_lang=int(r["lang"] != x["lang"]),
            )
    dev.require(
        sum(t["errors"] for t in result["all"].values())
        == read(root / "potential.json")["groups"]["all"]["control"],
        "Unexpected control errors",
    )
    return {"split_sha256": dev.DEV, "events_sha256": digest(events), "groups": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    args = parser.parse_args()
    save_json(args.out, calculate(args.task, args.root, args.events))
