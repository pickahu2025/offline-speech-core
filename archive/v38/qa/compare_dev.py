"""Paired offline QA for SpeechLab dev and synthetic playback experiments."""

import argparse
import csv
import json
import runpy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .verify_results import keyed, require, sha
else:
    from verify_results import keyed, require, sha


DEV = "a0bbbca6cb05347e2dda59578f69f0699b61fe14c03be029f0d5ff0db2037834"
SCORER = "2bdf845b61ea55a73b40989da2f8fbbe0b1e2badb3786cbe608aea6b19da94f7"
DEV_LABELS = "204cc55ab872edddf710cc81dbbfe9252c4603dbf47ed2244075e293359ea933"
QUIET = "e2b3853a517a82b297b6abfc56e86eea504cd1c13aa681f577ce7a1fdf45fd58"
SCHEDULE = "622a6c562bb142dd5374837d62f4498c35128141034a4fdd598bf788868bafd2"
CONDITIONS = ("quiet", "playback", "minus6", "minus12")
SPOKEN = {"command", "sentence"}
NOISE = {"background_only", "echo_only"}


@dataclass(frozen=True)
class Item:
    words: int
    errors: int
    empty: bool
    positive: bool
    detected: bool
    stage: str | None = None


def unique(entries):
    data = {}
    for key, value in entries:
        require(key not in data, "Duplicate JSON key")
        data[key] = value
    return data


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def fingerprint(keys):
    return sha("\n".join(sorted(keys)).encode())


def reference(task):
    raw = (task / "data/dev/labels.csv").read_bytes()
    require(sha(raw) == DEV_LABELS, "Unexpected dev labels")
    labels = keyed(raw, ("kind", "condition", "split", "text", "lang", "keyword"))
    require(all(r["split"] == "dev" for r in labels.values()), "Expected dev only")
    scorer = task / "metrics.py"
    require(sha(scorer.read_bytes()) == SCORER, "Unexpected scoring code")
    return labels, runpy.run_path(str(scorer))


def check_split(ids, size, expected):
    require(len(ids) == size and fingerprint(ids) == expected, "Wrong dev IDs")


def paired(before, after):
    require(before.keys() == after.keys() and before, "Unpaired input rows")
    group = [(x, after[k]) for k, x in before.items()]
    require(
        all((x.words, x.positive) == (y.words, y.positive) for x, y in group),
        "Different references",
    )
    spoken = [(x, y) for x, y in group if x.words]
    positives = [(x, y) for x, y in group if x.positive]
    negatives = [(x, y) for x, y in group if not x.positive]

    def transition(pairs, present):
        old = sum(present(x) for x, _ in pairs)
        new = sum(present(y) for _, y in pairs)
        raised = sum(not present(x) and present(y) for x, y in pairs)
        return {
            "n": len(pairs),
            "before": old,
            "after": new,
            "added": raised,
            "removed": old + raised - new,
        }

    words = sum(x.words for x, _ in spoken)
    old = sum(x.errors for x, _ in spoken)
    new = sum(y.errors for _, y in spoken)
    better = sum(x.errors > y.errors for x, y in spoken)
    worse = sum(x.errors < y.errors for x, y in spoken)
    result = {
        "items": len(group),
        "word_errors": {
            "words": words,
            "before": old,
            "after": new,
            "delta": new - old,
            "wer_change_pp": round(100 * (new - old) / words, 4) if words else None,
            "improved": better,
            "worse": worse,
            "unchanged": len(spoken) - better - worse,
        },
        "empty_speech": transition(spoken, lambda x: x.empty),
        "hits": transition(positives, lambda x: x.detected),
        "false_stops": transition(negatives, lambda x: x.detected),
    }
    recovered = [(x, y) for x, y in spoken if x.empty and not y.empty]
    result["recovered_speech"] = {
        "n": len(recovered),
        "exact": sum(y.errors == 0 for x, y in recovered),
        "improved": sum(y.errors < x.errors for x, y in recovered),
        "unchanged": sum(y.errors == x.errors for x, y in recovered),
        "worse": sum(y.errors > x.errors for x, y in recovered),
    }
    if spoken and all(x.stage is not None and y.stage is not None for x, y in spoken):
        result["window_without_text"] = transition(spoken, lambda x: x.stage != "text")
        result["window_changes"] = dict(
            sorted(
                Counter(
                    f"{x.stage} -> {y.stage}" for x, y in spoken if x.stage != y.stage
                ).items()
            )
        )
    return result


def detect(row, lang, scorer):
    norm = scorer["norm"]
    if row["keywords"].strip():
        found = {w[0] for kw in row["keywords"].split(";") if (w := norm(kw, lang))}
    else:
        found = set(norm(row["text"], lang))
    return bool(found & scorer["STOP"])


def benchmark(folder, labels, scorer):
    profile = read(folder / "profile.json")
    require(profile["split_sha256"] == DEV, "Unexpected profile split")
    predicted = keyed(
        (folder / "predictions.csv").read_bytes(), ("text", "keywords", "lang")
    )
    check_split(predicted, 214, DEV)
    events = read(folder / "events.json")
    require(
        events.keys() == predicted.keys()
        and all(isinstance(v, list) for v in events.values()),
        "Incomplete event log",
    )
    metrics = read(folder / "metrics.json")
    require(
        metrics["n_labels"] == metrics["n_pred"] == 214 and metrics["missing"] == 0,
        "Incomplete metrics",
    )
    results = {}
    for key, p in predicted.items():
        r = labels[key]
        lang = r["lang"]
        ref = scorer["norm"](r["text"], lang) if r["kind"] in SPOKEN else []
        hyp = scorer["norm"](p["text"], lang)
        errors = scorer["edits"](ref, hyp) if ref else 0
        results[key] = Item(
            len(ref),
            errors,
            not hyp,
            r["keyword"] in scorer["STOP"],
            detect(p, lang, scorer),
        )
    for lang in ("ru", "en"):
        subset = [
            v for k, v in results.items() if v.words and labels[k]["lang"] == lang
        ]
        count = sum(x.words for x in subset)
        errors = sum(x.errors for x in subset)
        stat = metrics["wer"][lang]
        require(
            len(subset) == stat["n"]
            and count
            and round(errors / count, 4) == stat["wer"],
            f"Inconsistent {lang} WER",
        )
    stops = metrics["keywords"]["stop"]
    positives = [x for x in results.values() if x.positive]
    false = sum(x.detected for x in results.values() if not x.positive)
    noise = [x for k, x in results.items() if labels[k]["kind"] in NOISE]
    require(
        len(positives) == stops["recall"]["all"]["n"]
        and round(sum(x.detected for x in positives) / len(positives), 4)
        == stops["recall"]["all"]["recall"]
        and false == stops["false_alarms"]["all"]["count"],
        "Inconsistent stop metrics",
    )
    require(
        len(noise) == metrics["phantom_text"]["items"]
        and sum(not x.empty for x in noise) == metrics["phantom_text"]["with_text"],
        "Inconsistent noise metrics",
    )
    return results


def benchmark_groups(a, b, labels):
    out = {"all": paired(a, b)}
    for condition in sorted({labels[k]["condition"] for k in a}):
        keys = [k for k in a if labels[k]["condition"] == condition]
        out[condition] = paired({k: a[k] for k in keys}, {k: b[k] for k in keys})
    for lang in ("ru", "en"):
        keys = [k for k in a if a[k].words and labels[k]["lang"] == lang]
        if keys:
            out[lang] = paired({k: a[k] for k in keys}, {k: b[k] for k in keys})
    noise = [k for k in a if labels[k]["kind"] in NOISE]
    out["background_text"] = {
        "n": len(noise),
        "before": sum(not a[k].empty for k in noise),
        "after": sum(not b[k].empty for k in noise),
        "added": sum(a[k].empty and not b[k].empty for k in noise),
        "removed": sum(not a[k].empty and b[k].empty for k in noise),
    }
    return out


def stress(data, labels, scorer):
    require(data["split"] == DEV, "Wrong development split")
    require("items" in data, "Aggregate-only stress results cannot be paired")
    require(set(data["summary"]) == set(CONDITIONS), "Incomplete condition summary")
    groups = {c: {} for c in CONDITIONS}
    starts = {}
    for row in data["items"]:
        key, condition, start = row["id"], row["condition"], row["start"]
        require(
            condition in groups and key not in groups[condition],
            "Unexpected or duplicate stress item",
        )
        require(
            type(start) is int
            and start >= 0
            and starts.setdefault(key, start) == start,
            "Changed playback offset",
        )
        label = labels[key]
        require(
            label["kind"] in SPOKEN and label["condition"] == "quiet",
            "Invalid quiet reference",
        )
        words = len(scorer["norm"](label["text"], label["lang"]))
        positive = label["keyword"] in scorer["STOP"]
        require(
            type(row["words"]) is int
            and row["words"] == words
            and words > 0
            and row["positive"] is positive,
            "Wrong reference counts",
        )
        require(
            type(row["errors"]) is int
            and row["errors"] >= 0
            and type(row["empty"]) is bool
            and type(row["detected"]) is bool
            and isinstance(row["stage"], str)
            and row["stage"].strip()
            and (not row["empty"] or row["errors"] == words),
            "Bad stress measurements",
        )
        groups[condition][key] = Item(
            words, row["errors"], row["empty"], positive, row["detected"], row["stage"]
        )
    for condition, group in groups.items():
        check_split(group, 42, QUIET)
        counts = Counter()
        for x in group.values():
            counts["items"] += 1
            counts["words"] += x.words
            counts["errors"] += x.errors
            counts["positives"] += x.positive
            counts["hits" if x.positive else "false"] += x.detected
            counts["stage/" + x.stage] += 1
        summary = data["summary"][condition]
        require(
            dict(counts) == summary
            and all(type(value) is int for value in summary.values()),
            f"Wrong summary for {condition}",
        )
    require(
        fingerprint(f"{key}:{offset}" for key, offset in starts.items()) == SCHEDULE,
        "Wrong robot playback schedule",
    )
    return groups


def compare(mode, baseline, candidate, task):
    labels, scorer = reference(task)
    if mode == "benchmark":
        a, b = [benchmark(path, labels, scorer) for path in (baseline, candidate)]
        comparison = benchmark_groups(a, b, labels)
    elif mode == "stress":
        a, b = [stress(read(path), labels, scorer) for path in (baseline, candidate)]
        comparison = {key: paired(a[key], b[key]) for key in CONDITIONS}
    else:
        raise ValueError("Expected benchmark or stress")

    def source_hash(path):
        source = path / "predictions.csv" if mode == "benchmark" else path
        return sha(source.read_bytes())

    return {
        "mode": mode,
        "split_sha256": DEV,
        "groups": comparison,
        "baseline_sha256": source_hash(baseline),
        "candidate_sha256": source_hash(candidate),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "stress"))
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.mode, args.baseline, args.candidate, args.task)
    except (OSError, ValueError, TypeError, KeyError, csv.Error, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
