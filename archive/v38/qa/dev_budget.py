"""Audit dev latency and word errors using final visible segments."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speechlab.breakdown import alignment
from qa.check_timeline import distribution, verify
from qa.compare_dev import DEV, SPOKEN, read, reference
from qa.compare_latency import validate
from qa.verify_results import keyed, require, sha, timestamp


@dataclass(frozen=True)
class Budget:
    decision: float
    preparation: float
    decode: float
    post: float
    input_wait: float
    scheduler: float
    decision_compute: float
    endpoint: str

    @property
    def instantaneous(self):
        return self.decision + self.preparation + self.post

    @property
    def total(self):
        return self.instantaneous + self.decode


@dataclass(frozen=True)
class Clip:
    language: str
    outcome: str
    words: int
    changes: tuple[int, int, int]
    budget: Budget | None


def last_visible(prediction, events):
    shown = []
    for part in events:
        if "lang" not in part:
            continue
        require(part["lang"] in {"ru", "en", "none"}, "Invalid event language")
        visible = not part["discarded"] and not part["address_hidden"]
        require(visible == (part["lang"] != "none"), "Inconsistent visible segment")
        if visible:
            shown.append(part)
    require(bool(shown) == bool(prediction["text_s"]), "Missing final segment")
    if not shown:
        return None
    final = shown[-1]
    require(
        prediction["lang"] in {s["lang"] for s in shown},
        "Predicted language absent from visible segments",
    )
    for field in ("eos_s", "text_s"):
        require(
            timestamp(prediction[field]) == round(final[field], 5),
            "Final segment disagrees with CSV",
        )
    return final


def durations(final, end):
    d = final["decision_s"]
    start, finish, text = (
        final[k] for k in ("decode_started_s", "decode_finished_s", "text_s")
    )
    received, base = final["input_s"], final["processing_start_s"]
    require(received <= base <= d <= start <= finish <= text, "Invalid stage order")
    return Budget(
        d - end,
        start - d,
        finish - start,
        text - finish,
        received - end,
        base - received,
        d - base,
        final["endpoint"],
    )


def word_errors(clips):
    words = sum(c.words for c in clips)
    s, d, i = (sum(c.changes[k] for c in clips) for k in range(3))
    return {
        "n": len(clips),
        "words": words,
        "substitutions": s,
        "deletions": d,
        "insertions": i,
        "errors": s + d + i,
        "wer": round((s + d + i) / words, 6) if words else None,
    }


STAGES = ("decision", "preparation", "decode", "post", "total", "instantaneous")


def describe(clips):
    timed = [c.budget for c in clips if c.budget is not None]
    stages = {k: distribution([getattr(t, k) for t in timed]) for k in STAGES}
    misses = {
        k: sum(round(getattr(t, k), 9) > 0.4 for t in timed)
        for k in ("decision", "total", "instantaneous")
    }
    return {
        "word_errors": word_errors(clips),
        "language_counts": dict(sorted(Counter(c.language for c in clips).items())),
        "missing_text_time": len(clips) - len(timed),
        "over_400ms": misses,
        "cut_over_100ms": sum(round(t.decision, 9) < -0.1 for t in timed),
        "negative_total": sum(t.total < 0 for t in timed),
        "ms": stages,
        "endpoints": dict(sorted(Counter(t.endpoint for t in timed).items())),
        "decision_parts_ms": {
            k: distribution([getattr(t, k) for t in timed])
            for k in ("input_wait", "scheduler", "decision_compute")
        },
        "input_over_400ms": sum(round(t.input_wait, 9) > 0.4 for t in timed),
    }


def summarize(clips):
    result = describe(clips)
    result["by_prediction"] = {
        kind: word_errors([c for c in clips if c.outcome == kind])
        for kind in ("empty", "wrong_language", "same_language")
    }
    threshold = result["ms"]["total"].get("p90")
    result["text_p90_tail"] = describe(
        [
            c
            for c in clips
            if c.budget is not None and round(c.budget.total * 1000, 6) >= threshold
        ]
    )
    return result


def audit(task, folder):
    labels, scorer = reference(task)
    profile = read(folder / "profile.json")
    require(profile["split_sha256"] == DEV, "Unexpected dev partition")
    events = read(folder / "events.json")
    verify("dev", events, profile)
    data = (folder / "predictions.csv").read_bytes()
    predictions = keyed(data, ("lang", "text", "text_s", "eos_s"))
    metrics = read(folder / "metrics.json")
    timed = validate("dev", labels, predictions, profile, metrics)
    require(events.keys() == predictions.keys(), "Mismatched event IDs")
    clips = []
    for key, pred in predictions.items():
        final = last_visible(pred, events[key])
        row = labels[key]
        require(
            (row["kind"] in SPOKEN) == (key in timed), "Unexpected dev speech group"
        )
        if key not in timed:
            continue
        lang = row["lang"]
        ref = scorer["norm"](row["text"], lang)
        hyp = scorer["norm"](pred["text"], lang)
        changes = alignment(ref, hyp)
        require(sum(changes) == scorer["edits"](ref, hyp), "Inconsistent edit distance")
        outcome = (
            "empty"
            if not hyp
            else "same_language"
            if pred["lang"] == lang
            else "wrong_language"
        )
        budget = durations(final, timestamp(row["speech_end_s"])) if final else None
        clips.append(Clip(lang, outcome, len(ref), changes, budget))
    groups = {"all": summarize(clips)}
    for lang in ("ru", "en"):
        subset = [c for c in clips if c.language == lang]
        groups[lang] = summarize(subset)
        count = groups[lang]["word_errors"]
        official = metrics["wer"][lang]
        require(
            count["n"] == official["n"]
            and round(count["errors"] / count["words"], 4) == official["wer"],
            "Unexpected language WER",
        )
    require(
        len(clips) == 162
        and groups["all"]["word_errors"]["words"] == 725
        and groups["all"]["ms"]["total"]["n"] == metrics["endpoint"]["text_n"],
        "Unexpected coverage or reference length",
    )
    return {
        "partition": "dev",
        "split_sha256": DEV,
        "predictions_sha256": sha(data),
        "recordings": len(predictions),
        "csv_text_p90_ms": round(1000 * metrics["endpoint"]["text_p90_s"], 6)
        if metrics["endpoint"]["text_n"]
        else None,
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.task, args.folder), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
