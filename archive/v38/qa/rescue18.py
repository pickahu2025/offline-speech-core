"""Audit two complete dev runs, including speech suppressed by the address gate."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from speechlab.breakdown import alignment
from speechlab.dataset import identifiers
from qa import compare_dev as dev
from qa import select17 as base
from qa.verify_results import require, sha

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "validation/v17/both/profile.json"
MANIFEST = ROOT / "configs/v18.json"
COUNTS = {
    "sentence": 85,
    "command": 77,
    "side_talk": 13,
    "conversation": 8,
    "background_only": 22,
    "echo_only": 9,
}
ACTIONS = {"unconfirmed", "duplex", "unsupported", "playback", "opened"}
REASONS = {
    "empty_decode",
    "duplex",
    "unsupported",
    "playback",
    "presence",
    "reference",
    "unconfirmed",
}


def profile_check(profile, control):
    pinned = dev.read(PROFILE)
    require(
        profile["rescue18"] in ({"off"} if control else {"safe", "full", "echo"}),
        "Unexpected rescue18 mode",
    )
    fingerprint = profile.get("rescue18_model")
    require(
        fingerprint is None
        if control
        else isinstance(fingerprint, str)
        and re.fullmatch("[0-9a-f]{64}", fingerprint)
        and fingerprint == dev.read(MANIFEST)["rescue18.npz"],
        "Invalid rescue18 model fingerprint",
    )
    for k, v in pinned.items():
        if isinstance(v, (str, bool)) or v is None or k == "endpoint_ms":
            require(
                k in profile and type(profile[k]) is type(v) and profile[k] == v,
                f"Incompatible profile: {k}",
            )
    for k, v in profile.items():
        require(
            k in pinned
            or k in {"rescue18", "rescue18_model"}
            or not isinstance(v, (str, bool)),
            f"Unexpected setting: {k}",
        )


@dataclass(frozen=True)
class Transcript:
    text: str
    hidden: bool
    state: str
    counts: Counter
    actions: Counter


def transcript(events, prediction):
    all_text, visible, words = [], [], []
    votes = Counter()
    counts = Counter()
    actions = Counter()
    for event in events:
        action = event.get("rescue_action", "")
        require(action == "" or action in ACTIONS, "Unknown rescue action")
        if action:
            require("branch" in event, "Action without a segment")
            actions[action] += 1
        keys = event["confirmed"]
        require(
            isinstance(keys, list)
            and all(isinstance(w, str) and w for w in keys)
            and bool(keys) == (event["issued_s"] is not None),
            "Invalid keyword trace",
        )
        words.extend(keys)
        text = event.get("human_text", "")
        require(
            isinstance(text, str) and (not text or text.strip()), "Invalid human text"
        )
        if "branch" not in event:
            require(not text, "Speech without segment")
            continue
        reason = event["discarded"]
        if reason:
            require(
                reason in REASONS and not text and not event.get("address_hidden"),
                "Inconsistent discard",
            )
            counts[reason] += 1
            continue
        require(
            reason == "" and text and type(event["address_hidden"]) is bool,
            "Missing pre-gate speech",
        )
        all_text.append(text)
        if event["address_hidden"]:
            counts["address_hidden"] += 1
            require(event["lang"] == "none", "Language exposed by address gate")
        else:
            counts["visible"] += 1
            require(event["lang"] in ("ru", "en"), "Unknown visible language")
            visible.append(text)
            votes[event["lang"]] += len(text)
    require(" ".join(visible) == prediction["text"], "Visible text disagrees with CSV")
    require(
        (votes.most_common(1)[0][0] if votes else "none") == prediction["lang"],
        "Language vote disagrees with CSV",
    )
    require(
        ";".join(dict.fromkeys(words)) == prediction["keywords"],
        "Keyword events disagree with CSV",
    )
    require(
        (prediction["addressed"] == "yes") == bool(visible or words),
        "Address decision disagrees with CSV",
    )
    require(
        bool(prediction["keyword_s"]) == bool(words),
        "Missing or unexpected signal time",
    )
    state = (
        "visible"
        if visible
        else "address_hidden"
        if all_text
        else "no_segment"
        if not counts
        else next(iter(counts))
        if len(counts) == 1
        else "multiple_discards"
    )
    return Transcript(
        " ".join(all_text), bool(counts["address_hidden"]), state, counts, actions
    )


@dataclass(frozen=True)
class Clip:
    trace: Transcript
    words: int
    emitted: int
    edits: tuple
    visible_errors: int
    visible_words: int
    addressed: bool
    stop: bool
    speechlab: bool
    issued: bool
    early: bool
    visible: str
    language: str
    keywords: str

    @property
    def errors(self):
        return sum(self.edits)


def clip(ref, pred, events, scorer):
    trace = transcript(events, pred)
    lang = ref["lang"]
    norm = scorer["norm"]
    truth = norm(ref["text"], lang)
    raw = norm(trace.text, lang)
    shown = norm(pred["text"], lang)
    require(bool(truth) == (ref["kind"] not in dev.NOISE), "Reference speech mismatch")
    counts = alignment(truth, raw)
    require(sum(counts) == scorer["edits"](truth, raw), "Alignment mismatch")
    keys = (
        {tokens[0] for k in pred["keywords"].split(";") if (tokens := norm(k, lang))}
        if pred["keywords"].strip()
        else set(shown)
    )
    first = min(
        (e for e in events if e["issued_s"] is not None),
        key=lambda e: e["issued_s"],
        default=None,
    )
    early = (
        first is not None
        and first.get("eos_s") is not None
        and first["issued_s"] < first["eos_s"]
    )
    return Clip(
        trace,
        len(truth),
        len(raw),
        counts,
        scorer["edits"](truth, shown),
        len(shown),
        pred["addressed"] == "yes",
        bool(keys & scorer["STOP"]),
        bool(keys & scorer["SPEECHLAB"]),
        bool(pred["keyword_s"]),
        early,
        pred["text"],
        pred["lang"],
        pred["keywords"],
    )


def action_check(events, mode):
    for e in events:
        if "branch" not in e:
            continue
        if mode == "off":
            require(
                "rescue_evidence" not in e and not e.get("rescue_action"),
                "Rescue in control",
            )
            continue
        evidence = e["rescue_evidence"]
        require(
            type(evidence["peak"]) in (int, float)
            and 0 <= evidence["peak"] <= 1
            and type(evidence["voiced"]) is int
            and evidence["voiced"] >= 0
            and type(evidence["opened"]) is bool
            and type(evidence["regular"]) is bool,
            "Invalid rescue evidence",
        )
        require(
            mode == "full" or not evidence["opened"], f"Segment opened in {mode} mode"
        )
        if mode == "echo" and e.get("rescue_action"):
            require(
                type(e.get("duplex_playback")) is int and e["duplex_playback"] >= 5,
                "Echo action without playback",
            )
        require(
            evidence["regular"] or (not e.get("probes") and e.get("issued_s") is None),
            "Command without independent speech",
        )
        if e["branch"] == "unconfirmed":
            continue
        action = e["rescue_action"]
        require(
            (action == "opened")
            == bool(evidence["opened"] and not evidence["regular"]),
            "Inconsistent rescue opening",
        )
        if action and e.get("human_text"):
            require(
                evidence["peak"] >= 0.95 and evidence["voiced"] >= 4,
                "Unconfirmed rescue text",
            )


def activation(logs):
    events = [
        e for sequence in logs.values() for e in sequence if "rescue_evidence" in e
    ]
    opened = [e for e in events if e["rescue_evidence"]["opened"]]
    return {
        "segments": len(events),
        "opened": len(opened),
        "then_regular": sum(e["rescue_evidence"]["regular"] for e in opened),
        "without_regular": sum(not e["rescue_evidence"]["regular"] for e in opened),
        "issued_after_opening": sum(e["issued_s"] is not None for e in opened),
        "issued_without_regular": sum(
            not e["rescue_evidence"]["regular"] and e["issued_s"] is not None
            for e in events
        ),
    }


def load(path, labels, scorer, *, control):
    profile = dev.read(path / "profile.json")
    profile_check(profile, control)
    run = base.load_run(path, labels, scorer)
    raw = (path / "events.json").read_bytes()
    require(sha(raw) == run.metadata["sha256"]["events.json"], "Event log changed")
    logs = json.loads(raw, object_pairs_hook=dev.unique)
    clips = {k: clip(labels[k], r, logs[k], scorer) for k, r in run.rows.items()}
    for events in logs.values():
        action_check(events, profile["rescue18"])
    run.metadata["activation"] = activation(logs)
    metrics = dev.read(path / "metrics.json")
    for field in ("stop", "speechlab"):
        eligible = [
            k for k in clips if labels[k]["keyword"] not in scorer[field.upper()]
        ]
        count = sum(getattr(clips[k], field) for k in eligible)
        stat = metrics["keywords"][field]
        require(
            count == stat["false_alarms"]["all"]["count"]
            and round(100 * count / len(eligible), 2)
            == stat["false_alarms_per_100_items"]["all"],
            "False alarms disagree",
        )
    return run, clips


def components(labels):
    parents = {}

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for k, r in labels.items():
        if r["kind"] in dev.NOISE:
            continue
        require(r["speaker"] not in ("", "-"), "Missing speaker")
        parents[k] = k
        for value in sorted(identifiers(r)):
            parents.setdefault(value, value)
            a, b = root(value), root(k)
            parents[max(a, b)] = min(a, b)
    return {k: root(k) for k in labels if k in parents}


def flags(a, b, keys, fn):
    return base.transition(*({k: bool(fn(d[k])) for k in keys} for d in (a, b)))


def effects(a, b, keys):
    old = sum(a[k].errors for k in keys)
    new = sum(b[k].errors for k in keys)
    return {
        "n": len(keys),
        "before": old,
        "after": new,
        "delta": new - old,
        "improved": sum(a[k].errors > b[k].errors for k in keys),
        "worse": sum(a[k].errors < b[k].errors for k in keys),
        "unchanged": sum(a[k].errors == b[k].errors for k in keys),
    }


def human(a, b, keys, clusters):
    speech = [k for k in keys if a[k].words]
    words = sum(a[k].words for k in keys)
    errors = effects(a, b, keys)
    errors.update(
        words=words,
        before_wer=errors["before"] / words if words else None,
        after_wer=errors["after"] / words if words else None,
        wer_change_pp=100 * errors["delta"] / words if words else None,
    )
    recovered = [k for k in speech if not a[k].emitted and b[k].emitted]
    lost = [k for k in speech if a[k].emitted and not b[k].emitted]

    def details(run):
        return {
            "emitted_words": sum(run[k].emitted for k in keys),
            "visible_errors": sum(run[k].visible_errors for k in keys),
            **{
                name: sum(run[k].edits[i] for k in keys)
                for i, name in enumerate(("substitutions", "deletions", "insertions"))
            },
        }

    report = {
        "word_errors": errors,
        "before": details(a),
        "after": details(b),
        "recovered_speech": {
            **effects(a, b, recovered),
            "exact": sum(not b[k].errors for k in recovered),
        },
        "regressed_speech": {
            **effects(a, b, lost),
            "previously_exact": sum(not a[k].errors for k in lost),
        },
        "empty_speech": flags(a, b, speech, lambda x: not x.emitted),
        "exact": flags(a, b, speech, lambda x: not x.errors),
        "visible_exact": flags(a, b, speech, lambda x: not x.visible_errors),
        "visible_text": flags(a, b, keys, lambda x: x.visible_words),
        "text": flags(a, b, keys, lambda x: x.emitted),
        "address_hidden": flags(a, b, keys, lambda x: x.trace.hidden),
        "addressed": flags(a, b, keys, lambda x: x.addressed),
    }
    if speech and len(speech) == len(keys):
        sample = [(clusters[k], a[k].words, a[k].errors, b[k].errors) for k in keys]
        stats = base.clustered(sample)
        stats["components"] = stats.pop("speakers")
        report["bootstrap"] = stats
    return report


def drops(a, b, keys):
    flows = defaultdict(list)
    for k in keys:
        flows[a[k].trace.state + " -> " + b[k].trace.state].append(k)

    def totals(run):
        counts = Counter()
        for k in keys:
            counts.update(run[k].trace.counts)
        return dict(sorted(counts.items()))

    return {
        "events_before": totals(a),
        "events_after": totals(b),
        "has_event": {
            name: flags(a, b, keys, lambda x, name=name: x.trace.counts[name])
            for name in sorted(totals(a).keys() | totals(b).keys())
        },
        "recordings": {
            name: effects(a, b, group) for name, group in sorted(flows.items())
        },
    }


def rescue_actions(a, b, keys):
    active = [k for k in keys if b[k].trace.actions]

    def results(group, action):
        return {
            **effects(a, b, group),
            "events": sum(
                sum(b[k].trace.actions.values())
                if not action
                else b[k].trace.actions[action]
                for k in group
            ),
            "visible_delta": sum(
                b[k].visible_errors - a[k].visible_errors for k in group
            ),
            "text": flags(a, b, group, lambda x: x.emitted),
            "addressed": flags(a, b, group, lambda x: x.addressed),
            "issued": flags(a, b, group, lambda x: x.issued),
        }

    report = {"any": results(active, None)}
    for action in sorted(ACTIONS):
        selected = [k for k in active if b[k].trace.actions[action]]
        if selected:
            report[action] = results(selected, action)
    return report


def commands(a, b, keys, labels, scorer):
    result = {
        "paired": {
            "n": len(keys),
            "human_text_changes": sum(a[k].trace.text != b[k].trace.text for k in keys),
            "visible_text_changes": sum(a[k].visible != b[k].visible for k in keys),
            "keyword_changes": sum(a[k].keywords != b[k].keywords for k in keys),
            "language_changes": sum(a[k].language != b[k].language for k in keys),
            "visible_improved": sum(
                a[k].visible_errors > b[k].visible_errors for k in keys
            ),
            "visible_worse": sum(
                a[k].visible_errors < b[k].visible_errors for k in keys
            ),
        }
    }
    for field in ("stop", "speechlab", "issued", "early"):
        vocab = scorer["SPEECHLAB" if field == "speechlab" else "STOP"]
        positive = [k for k in keys if labels[k]["keyword"] in vocab]
        negative = [k for k in keys if labels[k]["keyword"] not in vocab]
        hits = flags(a, b, positive, lambda x, field=field: getattr(x, field))
        alarms = flags(a, b, negative, lambda x, field=field: getattr(x, field))
        for name in ("before", "after"):
            alarms[name + "_per_100"] = (
                100 * alarms[name] / len(negative) if negative else None
            )
        result[field] = {"hits": hits, "false_alarms": alarms}
    return result


def audit(a, b, labels, scorer):
    require(a.keys() == b.keys() == labels.keys() and a, "Unpaired records")
    require(
        all(a[k].words == b[k].words and labels[k]["split"] == "dev" for k in labels),
        "Different reference or split",
    )
    clusters = components(labels)
    groups = defaultdict(list)
    for k in sorted(labels):
        kind = labels[k]["kind"]
        require(kind in COUNTS, "Invalid dev kind")
        groups["all"].append(k)
        groups[kind].append(k)
        if kind in dev.NOISE:
            groups["noise"].append(k)
        else:
            groups["speech"].append(k)
            groups["addressed" if kind in dev.SPOKEN else "side"].append(k)
        if kind == "command":
            groups[
                "stop" if labels[k]["keyword"] in scorer["STOP"] else "other_command"
            ].append(k)
    return {
        "human": {name: human(a, b, keys, clusters) for name, keys in groups.items()},
        "drops": {name: drops(a, b, keys) for name, keys in groups.items()},
        "rescue_actions": {
            name: rescue_actions(a, b, keys) for name, keys in groups.items()
        },
        "commands": {
            name: commands(a, b, keys, labels, scorer) for name, keys in groups.items()
        },
    }


def compare(task, control, candidate):
    labels, scorer = dev.reference(task)
    first, a = load(control, labels, scorer, control=True)
    second, b = load(candidate, labels, scorer, control=False)
    subset = {k: labels[k] for k in a}
    require(
        Counter(r["kind"] for r in subset.values()) == COUNTS
        and sum(v.words for v in a.values()) == 969,
        "Incorrect dev composition",
    )
    result = base.compare(first, second, labels)
    result.update(audit(a, b, subset, scorer))
    verified = result["groups"]["all"]["word_errors"]
    target = result["human"]["addressed"]
    require(
        all(
            target[field]["visible_errors"] == verified[field]
            for field in ("before", "after")
        ),
        "Visible WER mismatch",
    )
    alarms = result["commands"]["all"]
    require(
        alarms["stop"]["hits"] == result["groups"]["all"]["hits"],
        "Command count mismatch",
    )
    for i, run in (("before", first), ("after", second)):
        require(
            alarms["early"]["hits"][i] == run.metadata["same_turn"]["correct_early"],
            "Early command count mismatch",
        )
    if result["commands"]["command"]["paired"]["visible_worse"]:
        result["warnings"].append("visible_command_regressions")
    if alarms["early"]["hits"]["removed"]:
        result["warnings"].append("lost_early_hits")
    for group in ("speech", "side_talk", "conversation", "noise", "command"):
        if result["human"][group]["word_errors"]["delta"] > 0:
            result["warnings"].append("more_pre_gate_errors_" + group)
    for field in ("stop", "issued", "speechlab"):
        if result["commands"]["all"][field]["false_alarms"]["added"]:
            result["warnings"].append("new_false_alarms_" + field)
    if result["human"]["side"]["addressed"]["added"]:
        result["warnings"].append("new_side_address")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task", "control", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=name != "out")
    args = parser.parse_args()
    try:
        report = (
            json.dumps(
                compare(args.task, args.control, args.candidate),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report, encoding="utf-8")
        else:
            print(report, end="")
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
