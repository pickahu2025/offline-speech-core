"""Paired, speaker-clustered comparison against the v15 control on dev only."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from speechlab.breakdown import alignment
from speechlab.interruption_report import same_turn
from qa import compare_dev as dev
from qa.check_timeline import verify
from qa.compare_latency import compare_records, validate
from qa.dev_budget import last_visible
from qa.uncertainty import paired as bootstrap
from qa.verify_results import keyed, require, sha, timestamp

CONTROL = Path(__file__).resolve().parents[1] / "validation/v16/control/profile.json"
SEED = 1717
DRAWS = 10000
FIELDS = ("text", "keywords", "keyword_s", "addressed", "lang", "eos_s", "text_s")
NO_FOCUS = {
    "pulse": False,
    "scene_mode": "off",
    "scene_model": None,
    "consensus_pulse": False,
    "focus_mode": "off",
    "focus_model": None,
    "wiener": None,
}


@dataclass
class Run:
    rows: dict
    items: dict
    edits: dict
    times: dict | None
    metadata: dict


def control_profile(profile):
    expected = dev.read(CONTROL)
    settings = {
        k: v
        for k, v in expected.items()
        if isinstance(v, (bool, str)) or k == "endpoint_ms"
    }
    for key, value in profile.items():
        require(
            key in expected or key in NO_FOCUS or not isinstance(value, (str, bool)),
            f"Control mismatch: unknown setting {key}",
        )
    for k, v in (settings | NO_FOCUS).items():
        actual = profile.get(k, NO_FOCUS.get(k))
        require(actual == v and type(actual) is type(v), f"Control mismatch: {k}")


def decode_rows(data):
    rows = keyed(data, FIELDS)
    dev.check_split(rows, 214, dev.DEV)
    for p in rows.values():
        require(p["lang"] in ("ru", "en", "none"), "Expected a language or none")
        require(p["addressed"] in ("yes", "no"), "Incomplete address prediction")
        for field in ("eos_s", "text_s", "keyword_s"):
            if p[field]:
                timestamp(p[field])
    return rows


def score(labels, rows, scorer):
    items = {}
    parts = {}
    for k, p in rows.items():
        ref = labels[k]
        require(ref["split"] == "dev", "Expected dev only")
        lang = ref["lang"]
        truth = scorer["norm"](ref["text"], lang) if ref["kind"] in dev.SPOKEN else []
        hyp = scorer["norm"](p["text"], lang)
        errors = scorer["edits"](truth, hyp) if truth else 0
        items[k] = dev.Item(
            len(truth),
            errors,
            not hyp,
            ref["keyword"] in scorer["STOP"],
            dev.detect(p, lang, scorer),
        )
        if truth:
            parts[k] = alignment(truth, hyp)
            require(sum(parts[k]) == errors, "Edit alignment mismatch")
    return items, parts


def language(rows, labels):
    return {
        k: p["lang"]
        == (labels[k]["lang"] if labels[k]["lang"] in ("ru", "en") else "none")
        for k, p in rows.items()
        if labels[k]["kind"] in dev.SPOKEN | dev.NOISE
    }


def addresses(rows, labels):
    def flags(truth):
        return [
            r["addressed"] == "yes"
            for k, r in rows.items()
            if labels[k]["addressed"] == truth
        ]

    target, other = flags("yes"), flags("no")
    require(len(target) + len(other) == len(rows), "Invalid address labels")
    tp, fp = sum(target), sum(other)
    fn, tn = len(target) - tp, len(other) - fp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def verify_groups(labels, items, metrics):
    for group, condition in (
        ("kind/sentence", lambda r: r["kind"] == "sentence"),
        ("kind/command", lambda r: r["kind"] == "command"),
        ("en_accented", lambda r: bool(r["accent"])),
        ("en_children", lambda r: r["who"].startswith("ребенок")),
        ("ru/teen", lambda r: r["lang"] == "ru" and r["who"] == "подросток"),
    ):
        subset = [v for k, v in items.items() if v.words and condition(labels[k])]
        stat = metrics["wer"][group]
        require(
            len(subset) == stat["n"]
            and subset
            and round(sum(v.errors for v in subset) / sum(v.words for v in subset), 4)
            == stat["wer"],
            f"Inconsistent WER for {group}",
        )


def load_run(path, labels, scorer, *, control=False, csv_only=False):
    require(not (control and csv_only), "Control must be a benchmark directory")
    data = (path if csv_only else path / "predictions.csv").read_bytes()
    rows = decode_rows(data)
    items, parts = score(labels, rows, scorer)
    require(
        len(parts) == 162 and sum(v.words for v in items.values()) == 725,
        "Wrong speech coverage",
    )
    meta = {"predictions_sha256": sha(data), "csv_only": csv_only}
    if csv_only:
        return Run(rows, items, parts, None, meta)
    profile = dev.read(path / "profile.json")
    if control:
        control_profile(profile)
    metrics = dev.read(path / "metrics.json")
    events = dev.read(path / "events.json")
    require(items == dev.benchmark(path, labels, scorer), "Recomputed scores disagree")
    verify_groups(labels, items, metrics)
    addressed = addresses(rows, labels)
    require(
        all(round(v, 4) == metrics["addressed"][k] for k, v in addressed.items()),
        "Inconsistent address metrics",
    )
    verify("dev", events, profile)
    times = validate("dev", labels, rows, profile, metrics)
    require(times.keys() == parts.keys(), "Different speech and timing IDs")
    for k, p in rows.items():
        last_visible(p, events[k])
    langs = language(rows, labels)
    require(
        len(langs) == metrics["language"]["n"] == metrics["language"]["answered"]
        and round(sum(langs.values()) / len(langs), 4)
        == metrics["language"]["accuracy"],
        "Language score mismatch",
    )
    meta["sha256"] = {
        name: sha((path / name).read_bytes())
        for name in ("profile.json", "metrics.json", "events.json")
    }
    meta["same_turn"] = same_turn(
        [labels[k] for k in rows], list(rows.values()), events
    )
    meta["hardware"] = profile["hardware"]
    meta["settings"] = {
        k: v
        for k, v in profile.items()
        if isinstance(v, (str, bool)) or k == "endpoint_ms"
    }
    return Run(rows, items, parts, times, meta)


def transition(old, new):
    require(old.keys() == new.keys(), "Unpaired statuses")
    return {
        "n": len(old),
        "before": sum(old.values()),
        "after": sum(new.values()),
        "added": sum(not old[k] and new[k] for k in old),
        "removed": sum(old[k] and not new[k] for k in old),
    }


def clustered(samples):
    require(
        all(s and s != "-" and "|" not in s for s, *_ in samples),
        "Missing or ambiguous speaker",
    )
    if len({s for s, *_ in samples}) < 2:
        return {"speakers": len({s for s, *_ in samples}), "interval_pp": None}
    return bootstrap(samples, seed=SEED, rounds=DRAWS)


def subtotal(run, keys):
    s, d, i = (sum(run.edits[k][j] for k in keys) for j in range(3))
    return {
        "replacements": s,
        "deletions": d,
        "insertions": i,
        "exact": sum(run.items[k].errors == 0 for k in keys),
        "empty_words": sum(run.items[k].words for k in keys if run.items[k].empty),
    }


def effects(a, b, keys):
    old = sum(a.items[k].errors for k in keys)
    new = sum(b.items[k].errors for k in keys)
    return {"n": len(keys), "before": old, "after": new, "delta": new - old}


def summarize(a, b, keys, labels, total):
    before = {k: a.items[k] for k in keys}
    after = {k: b.items[k] for k in keys}
    report = dev.paired(before, after)
    speech = [k for k in keys if before[k].words]
    if not speech:
        return report
    stat = report["word_errors"]
    stat["before_wer"] = stat["before"] / stat["words"]
    stat["after_wer"] = stat["after"] / stat["words"]
    stat["relative_reduction_pct"] = (
        -100 * stat["delta"] / stat["before"] if stat["before"] else None
    )
    stat["contribution_pp"] = 100 * stat["delta"] / total
    stat["max_wer_reduction_if_perfect_pp"] = 100 * stat["before"] / total
    samples = [
        (labels[k]["speaker"], before[k].words, before[k].errors, after[k].errors)
        for k in speech
    ]
    report["bootstrap"] = clustered(samples)
    report["edits"] = {"before": subtotal(a, speech), "after": subtotal(b, speech)}
    report["changed_text"] = sum(a.rows[k]["text"] != b.rows[k]["text"] for k in speech)
    report["language_correct"] = transition(
        *({k: r.rows[k]["lang"] == labels[k]["lang"] for k in speech} for r in (a, b))
    )
    flows = defaultdict(list)

    def state(run, k):
        if run.items[k].empty:
            return "empty"
        return (
            "correct_language"
            if run.rows[k]["lang"] == labels[k]["lang"]
            else "wrong_language"
        )

    for k in speech:
        flows[state(a, k) + "_to_" + state(b, k)].append(k)
    report["output_transitions"] = {
        name: effects(a, b, group) for name, group in sorted(flows.items())
    }
    return report


def cut_stats(a, b):
    if a is None or b is None:
        return None
    paired = compare_records(a, b)
    cuts = paired["early_cuts_all"]
    decisions = paired["eos"]
    for field in ("before", "after"):
        n = len(a) - decisions["missing_" + field]
        cuts["rate_" + field] = cuts[field] / n if n else None
    return {
        k: paired[k]
        for k in (
            "early_cuts_all",
            "early_cuts_paired",
            "text_in_400ms_no_cut",
            "eos",
            "text",
        )
    }


def compare(a, b, labels):
    require(
        a.rows.keys() == b.rows.keys() and a.edits.keys() == b.edits.keys(),
        "Unpaired results",
    )
    buckets = defaultdict(list)
    for k in sorted(a.rows):
        row = labels[k]
        buckets["all"].append(k)
        buckets["cond/" + row["condition"]].append(k)
        if k not in a.edits:
            continue
        for group in (
            row["kind"],
            row["lang"],
            row["lang"] + "/" + row["kind"],
        ):
            buckets[group].append(k)
        if row["lang"] == "ru" and row["who"] == "подросток":
            buckets["ru/teen"].append(k)
        if row["accent"]:
            buckets["en_accented"].append(k)
        if row["who"].startswith("ребенок"):
            buckets["en_children"].append(k)
    total = sum(x.words for x in a.items.values())
    require(total > 0, "No scored words")
    groups = {
        name: summarize(a, b, keys, labels, total) for name, keys in buckets.items()
    }
    overall = groups["all"]
    require(
        sum(groups[t]["word_errors"]["delta"] for t in dev.SPOKEN if t in groups)
        == overall["word_errors"]["delta"],
        "Category mismatch",
    )
    comparison = dev.benchmark_groups(a.items, b.items, labels)
    language_change = transition(language(a.rows, labels), language(b.rows, labels))
    timing = cut_stats(a.times, b.times)
    addr_a, addr_b = addresses(a.rows, labels), addresses(b.rows, labels)
    monitor = {
        "lower_addressed_f1": addr_b["f1"] < addr_a["f1"],
        "lost_stop_hits": overall["hits"]["removed"] > 0,
        "new_false_stops": overall["false_stops"]["added"] > 0,
        "fewer_stops": overall["hits"]["after"] < overall["hits"]["before"],
        "more_false_stops": overall["false_stops"]["after"]
        > overall["false_stops"]["before"],
        "more_empty": overall["empty_speech"]["after"]
        > overall["empty_speech"]["before"],
        "less_language_accuracy": language_change["after"] < language_change["before"],
        "more_noise_text": comparison["background_text"]["after"]
        > comparison["background_text"]["before"],
        "timing_unverified": timing is None,
    }
    for target in ("ru", "ru/teen", "en_children", "en_accented"):
        if target in groups:
            monitor["more_errors_" + target] = (
                groups[target]["word_errors"]["delta"] > 0
            )
    if timing:
        if "same_turn" in a.metadata and "same_turn" in b.metadata:
            monitor["fewer_early_stop_hits"] = (
                b.metadata["same_turn"]["correct_early"]
                < a.metadata["same_turn"]["correct_early"]
            )
        if "hardware" in a.metadata and "hardware" in b.metadata:
            monitor["different_cpu"] = any(
                a.metadata["hardware"].get(k) != b.metadata["hardware"].get(k)
                for k in ("cpu", "machine", "platform")
            )
        cuts = timing["early_cuts_all"]
        if cuts["rate_before"] is not None and cuts["rate_after"] is not None:
            monitor["higher_early_cut_rate"] = cuts["rate_after"] > cuts["rate_before"]
        monitor["more_early_cuts"] = cuts["after"] > cuts["before"]
        monitor["lost_endpoints"] = timing["eos"]["lost_ms"]["n"] > 0
        monitor["new_early_cuts_on_shared"] = timing["early_cuts_paired"]["added"] > 0
    bounds = overall["bootstrap"]["interval_pp"]
    return {
        "split": "dev",
        "independent_evaluation": False,
        "split_sha256": dev.DEV,
        "labels_sha256": dev.DEV_LABELS,
        "scorer_sha256": dev.SCORER,
        "seed": SEED,
        "draws": DRAWS,
        "control": a.metadata,
        "candidate": b.metadata,
        "groups": groups,
        "background_text": comparison["background_text"],
        "language_correct_including_noise": language_change,
        "echo80_stops": comparison.get("echo80", {}).get("hits"),
        "addressed": {"before": addr_a, "after": addr_b},
        "timing": timing,
        "warnings": [k for k, v in monitor.items() if v],
        "wer_interval_below_zero": bounds[1] < 0 if bounds else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidate", type=Path)
    group.add_argument("--candidate-csv", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        labels, scorer = dev.reference(args.task)
        a = load_run(args.control, labels, scorer, control=True)
        b = load_run(
            args.candidate or args.candidate_csv,
            labels,
            scorer,
            csv_only=args.candidate_csv is not None,
        )
        report = json.dumps(
            compare(a, b, labels), indent=2, ensure_ascii=False, allow_nan=False
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        csv.Error,
        AttributeError,
        IndexError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
