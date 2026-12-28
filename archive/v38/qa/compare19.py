"""Recompute paired validation results for the v17 control and v19 enhancement."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from speechlab.breakdown import alignment
from qa import compare_dev as dev
from qa import rescue18 as speech
from qa import select17 as base
from qa import stop_pairs
from qa.compare_latency import compare_records
from qa.verify_results import check_latency, require, sha, timestamp

MANIFEST = Path(__file__).resolve().parents[1] / "configs/v19.json"
ECHO = ("echo60", "echo80", "echo100")


@dataclass(frozen=True)
class Study:
    run: base.Run
    clips: dict
    delays: dict


def profile_check(profile, *, control):
    require(
        "enhance19" in profile and "enhance19_model" in profile,
        "Missing enhancement settings",
    )
    settings = dict(profile)
    mode = settings.pop("enhance19")
    model = settings.pop("enhance19_model")
    require(
        mode in ({"off"} if control else {"linear", "neural", "mask"}),
        "Unexpected enhancement mode",
    )
    require(
        (model is None and mode == "off")
        or (
            mode != "off"
            and isinstance(model, str)
            and len(model) == 64
            and model == dev.read(MANIFEST)["enhance19.npz"]
        ),
        "Invalid enhancement fingerprint",
    )
    speech.profile_check(settings, True)


def read_checked(path, run):
    raw = path.read_bytes()
    require(
        sha(raw) == run.metadata["sha256"][path.name], "Inputs changed during audit"
    )
    return json.loads(raw, object_pairs_hook=dev.unique)


def load(path, labels, scorer, *, control):
    run = base.load_run(path, labels, scorer)
    profile = read_checked(path / "profile.json", run)
    profile_check(profile, control=control)
    events = read_checked(path / "events.json", run)
    metrics = read_checked(path / "metrics.json", run)
    run.metadata["settings"]["enhance19_model"] = profile["enhance19_model"]
    run.metadata["performance"] = {
        k: profile[k]
        for k in (
            "rtf",
            "audio_s",
            "wall_s",
            "cpu_s",
            "front_ms",
            "queue_ms",
            "front_with_queue_ms",
            "front_over_50_ms",
        )
    }
    short = Counter(
        labels[k]["condition"]
        for k, sequence in events.items()
        for event in sequence
        if event.get("short_enhanced")
    )
    require(not control or not short, "Unexpected enhancement in control")
    run.metadata["short_enhanced_segments"] = dict(sorted(short.items()))
    clips = {}
    delays = {}
    for k, row in run.rows.items():
        ref = labels[k]
        speech.action_check(events[k], "off")
        item = speech.clip(ref, row, events[k], scorer)
        require(not item.trace.actions, "Unexpected rescue action")
        clips[k] = item
        if ref["keyword"] in scorer["STOP"] and item.stop and item.issued:
            delays[k] = timestamp(row["keyword_s"]) - timestamp(ref["speech_end_s"])
    for field in ("stop", "speechlab"):
        stats = metrics["keywords"][field]
        negatives = [
            k for k in clips if labels[k]["keyword"] not in scorer[field.upper()]
        ]
        false = sum(getattr(clips[k], field) for k in negatives)
        require(
            false == stats["false_alarms"]["all"]["count"]
            and round(100 * false / len(negatives), 2)
            == stats["false_alarms_per_100_items"]["all"],
            "False alarms disagree",
        )
    stats = metrics["keywords"]["stop"]["latency_after_word_end_s"]
    check_latency(list(delays.values()), stats["n"], stats["p50"], stats["p90"])
    return Study(run, clips, delays)


def align_tokens(ref, hyp):
    cost = [list(range(len(hyp) + 1))]
    for i, correct in enumerate(ref, 1):
        row = [i]
        for j, word in enumerate(hyp, 1):
            row.append(
                min(
                    cost[-1][j - 1] + int(correct != word), cost[-1][j] + 1, row[-1] + 1
                )
            )
        cost.append(row)
    i, j = len(ref), len(hyp)
    tokens = [None] * i
    additions = Counter()
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + int(ref[i - 1] != hyp[j - 1]):
            tokens[i - 1] = hyp[j - 1]
            i -= 1
            j -= 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            additions[i, hyp[j - 1]] += 1
            j -= 1
    deletions = tokens.count(None)
    substitutions = sum(
        word is not None and word != expected
        for word, expected in zip(tokens, ref, strict=True)
    )
    require(
        (substitutions, deletions, additions.total()) == alignment(ref, hyp),
        "Edit decomposition mismatch",
    )
    return tokens, additions


def word_flow(ref, old, new):
    first, before = align_tokens(ref, old)
    second, after = align_tokens(ref, new)
    corrected = broken = from_blank = to_blank = wrong_to_wrong = 0
    for target, a, b in zip(ref, first, second, strict=True):
        if a == b:
            continue
        if b == target:
            corrected += 1
            from_blank += int(a is None)
        elif a == target:
            broken += 1
            to_blank += int(b is None)
        else:
            wrong_to_wrong += 1
    removed = (before - after).total()
    added = (after - before).total()
    return {
        "n": 1,
        "words": len(ref),
        "changed": int(old != new),
        "corrected": corrected,
        "regressed": broken,
        "from_deletion": from_blank,
        "to_deletion": to_blank,
        "different_mistake": wrong_to_wrong,
        "new_insertions": added,
        "removed_insertions": removed,
        "delta": broken - corrected + added - removed,
    }


def flows(a, b, labels, scorer, *, visible):
    result = {}
    norm = scorer["norm"]
    for k, x in a.items():
        y = b[k]
        lang = labels[k]["lang"]
        ref = norm(labels[k]["text"], lang)
        old = norm(x.visible if visible else x.trace.text, lang)
        new = norm(y.visible if visible else y.trace.text, lang)
        counts = word_flow(ref, old, new)
        expected = (
            y.visible_errors - x.visible_errors if visible else y.errors - x.errors
        )
        require(counts["delta"] == expected, "Word change mismatch")
        result[k] = counts
    return result


def total_flow(records, keys):
    total = Counter()
    for k in keys:
        total.update(records[k])
    return dict(total)


def slices(labels, scorer):
    groups = {"all": list(labels)}
    for k, r in labels.items():
        condition = r["condition"]
        names = [
            r["kind"],
            "cond/" + condition,
            "echo" if condition in ECHO else "outside_echo",
        ]
        names.append(
            "addressed"
            if r["kind"] in dev.SPOKEN
            else "noise"
            if r["kind"] in dev.NOISE
            else "side"
        )
        if r["kind"] not in dev.NOISE:
            names.append("speech")
            if condition in ECHO:
                names.extend(("echo_speech", "speech/" + condition))
        if r["kind"] in dev.SPOKEN:
            length = round(
                timestamp(r["speech_end_s"]) - timestamp(r["speech_start_s"]), 9
            )
            require(length > 0, "Invalid reference duration")
            size = "short" if length < 1.12 else "long"
            names.append(size)
            if condition in ECHO:
                names.append("echo/" + size)
        if r["kind"] == "command":
            names.append("stop" if r["keyword"] in scorer["STOP"] else "other_command")
        for name in names:
            groups.setdefault(name, []).append(k)
    return groups


def timing(a, b, keys, labels, scorer):
    targets = {k for k in keys if labels[k]["keyword"] in scorer["STOP"]}
    eligible = {k for k in keys if labels[k]["kind"] in dev.SPOKEN}
    if not eligible:
        return None
    before, after = ({k: x.run.times[k] for k in sorted(eligible)} for x in (a, b))
    results = compare_records(before, after)
    stops = stop_pairs.summarize(
        *({k: t for k, t in x.delays.items() if k in targets} for x in (a, b)), targets
    )
    return {
        "eligible": len(eligible),
        "stop": stops,
        "text": results["text"],
        "eos": results["eos"],
        "text_in_400ms_no_cut": results["text_in_400ms_no_cut"],
        "early_cuts": results["early_cuts_all"],
        "stable_text": results["stable_output_no_cut"]["text"],
    }


def audit(a, b, labels, scorer):
    x, y = a.clips, b.clips
    require(x.keys() == y.keys() == labels.keys() and x, "Unpaired records")
    require(
        all(
            r["split"] == "dev" and x[k].words == y[k].words for k, r in labels.items()
        ),
        "Different references",
    )
    areas = slices(labels, scorer)
    result = base.compare(a.run, b.run, labels)
    clusters = speech.components(labels)
    human = flows(x, y, labels, scorer, visible=False)
    visible = flows(x, y, labels, scorer, visible=True)
    for name in ("human", "commands", "drops", "word_flow", "latency"):
        result[name] = {}
    for name, keys in areas.items():
        addressed = [k for k in keys if labels[k]["kind"] in dev.SPOKEN]
        if name not in result["groups"] and addressed:
            result["groups"][name] = base.summarize(
                a.run,
                b.run,
                keys,
                labels,
                result["groups"]["all"]["word_errors"]["words"],
            )
        result["human"][name] = speech.human(x, y, keys, clusters)
        result["commands"][name] = speech.commands(x, y, keys, labels, scorer)
        result["drops"][name] = speech.drops(x, y, keys)
        result["word_flow"][name] = {
            "human": total_flow(human, keys),
            "visible": total_flow(visible, keys),
        }
        if addressed:
            result["latency"][name] = timing(a, b, keys, labels, scorer)
            official = total_flow(visible, addressed)
            result["word_flow"][name]["addressed"] = official
            require(
                official["delta"] == result["groups"][name]["word_errors"]["delta"],
                "Addressed and official errors disagree",
            )
    all_signals = result["commands"]["all"]
    require(
        all_signals["stop"]["hits"] == result["groups"]["all"]["hits"],
        "Stop count mismatch",
    )
    for field, study in (("before", a), ("after", b)):
        require(
            all_signals["early"]["hits"][field]
            == study.run.metadata["same_turn"]["correct_early"],
            "Early signal count mismatch",
        )
    warnings = result["warnings"]
    for group in ("all", "echo", "outside_echo", *("cond/" + c for c in ECHO)):
        if (
            group in result["groups"]
            and result["groups"][group]["word_errors"]["delta"] > 0
        ):
            warnings.append("more_addressed_errors_" + group)
    for signal in ("issued", "early", "speechlab"):
        if all_signals[signal]["hits"]["removed"]:
            warnings.append("lost_hits_" + signal)
        if all_signals[signal]["false_alarms"]["added"]:
            warnings.append("new_false_alarms_" + signal)
    for group in (
        "speech",
        "side",
        "noise",
        "command",
        "outside_echo",
        *("cond/" + c for c in ECHO),
    ):
        if group in areas and result["human"][group]["word_errors"]["delta"] > 0:
            warnings.append("more_pre_gate_errors_" + group)
    for name in ("side", "noise"):
        if name in areas and result["human"][name]["addressed"]["added"]:
            warnings.append("new_false_address_" + name)
    if "command" in areas and result["commands"]["command"]["paired"]["visible_worse"]:
        warnings.append("command_regressions")
    return result


def compare(task, control, candidate):
    labels, scorer = dev.reference(task)
    a = load(control, labels, scorer, control=True)
    b = load(candidate, labels, scorer, control=False)
    subset = {k: labels[k] for k in sorted(a.clips)}
    require(
        Counter(r["kind"] for r in subset.values()) == speech.COUNTS
        and sum(v.words for v in a.clips.values()) == 969,
        "Incorrect dev composition",
    )
    return audit(a, b, subset, scorer)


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
