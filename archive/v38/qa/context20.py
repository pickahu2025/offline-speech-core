"""Compare complete v20 dev runs using control-only boundary strata."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from speechlab.common import save_json
from speechlab.router import digest
from qa import compare19, rescue18, select17
from qa import compare_dev as dev
from qa.boundaries19 import category
from qa.verify_results import check_latency, require, sha, timestamp

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "validation/v19/control/profile.json"
MODEL = ROOT / "models/context20.npz"
TRAINING = ROOT / "validation/v20/training.json"
MODES = {"adaptive", "silence", "ambient"}


def profile_check(profile, *, control):
    pinned = dev.read(CONTROL)
    expected = pinned.keys() | (
        set() if control else {"context20", "context20_model", "context20_counts"}
    )
    require(profile.keys() == expected, "Unexpected profile fields")
    compare19.profile_check({k: profile[k] for k in pinned}, control=True)
    require(profile["rescue18_model"] is None, "Unexpected rescue weights")
    if control:
        return
    counts = profile["context20_counts"]
    require(profile["context20"] in MODES, "Unexpected context mode")
    training = dev.read(TRAINING)
    require(
        training["validation"] == dev.DEV
        and profile["context20_model"] == training["sha256"] == digest(MODEL),
        "Mismatched context model",
    )
    require(
        isinstance(counts, dict)
        and counts.keys() <= {"checked", "extended", "frames"}
        and all(type(n) is int and n >= 0 for n in counts.values())
        and counts.get("checked", 0) >= counts.get("extended", 0)
        and counts.get("frames", 0) >= counts.get("extended", 0)
        and counts.get("frames", 0) <= 24 * counts.get("extended", 0),
        "Invalid context diagnostics",
    )


def check_context(events, mode, counts):
    schedule = []
    for key in sorted(events):
        for event in events[key]:
            if "context20" not in event:
                continue
            item = event["context20"]
            require(
                mode in MODES
                and isinstance(item, dict)
                and item.get("mode") == mode
                and type(item.get("probability")) in (float, int)
                and 0 <= item["probability"] <= 1
                and type(item.get("frames")) is int
                and 0 <= item["frames"] <= 24
                and (item["frames"] > 0) == (item["probability"] >= 0.60),
                "Inconsistent context event",
            )
            schedule.append(
                (
                    key,
                    event["opened_s"],
                    event["input_s"],
                    item["probability"],
                    item["frames"],
                )
            )
    extended = sum(row[-1] > 0 for row in schedule)
    frames = sum(row[-1] for row in schedule)
    require(
        len(schedule) <= counts.get("checked", 0)
        and extended <= counts.get("extended", 0)
        and frames <= counts.get("frames", 0),
        "Event counts exceed context diagnostics",
    )
    return {
        "marked": len(schedule),
        "extended": extended,
        "frames": frames,
        "schedule_sha256": sha(
            json.dumps(schedule, separators=(",", ":"), allow_nan=False).encode()
        ),
    }


def study(path, labels, scorer, *, control):
    run = select17.load_run(path, labels, scorer)
    profile = compare19.read_checked(path / "profile.json", run)
    profile_check(profile, control=control)
    events = compare19.read_checked(path / "events.json", run)
    metrics = compare19.read_checked(path / "metrics.json", run)
    require(
        sha((path / "predictions.csv").read_bytes())
        == run.metadata["predictions_sha256"],
        "Predictions changed during comparison",
    )
    run.metadata["context20_events"] = check_context(
        events, profile.get("context20"), profile.get("context20_counts", {})
    )
    if not control:
        run.metadata["context20_counts"] = profile["context20_counts"]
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
    clips, delays = {}, {}
    for key, row in run.rows.items():
        ref = labels[key]
        rescue18.action_check(events[key], "off")
        require(
            not any(e.get("short_enhanced") for e in events[key]),
            "Unexpected enhancement",
        )
        clip = rescue18.clip(ref, row, events[key], scorer)
        require(not clip.trace.actions, "Unexpected rescue")
        clips[key] = clip
        if ref["keyword"] in scorer["STOP"] and clip.stop and clip.issued:
            delays[key] = timestamp(row["keyword_s"]) - timestamp(ref["speech_end_s"])
    latency = metrics["keywords"]["stop"]["latency_after_word_end_s"]
    check_latency(list(delays.values()), **latency)
    return compare19.Study(run, clips, delays), events, metrics


def baseline_slices(labels, events):
    require(labels.keys() == events.keys(), "Different control event coverage")
    slices = defaultdict(list)
    for k in sorted(labels):
        row = labels[k]
        if row["kind"] not in dev.SPOKEN:
            continue
        regions = [(e["start_s"], e["end_s"]) for e in events[k] if e.get("human_text")]
        tag = category(
            timestamp(row["speech_start_s"]), timestamp(row["speech_end_s"]), regions
        )
        if tag != "late":
            slices["baseline/" + tag].append(k)
        label = "baseline/" + ("late" if tag == "late" else "not_late")
        slices[label].append(k)
        for group in (row["condition"], row["lang"], row["kind"]):
            slices[label + "/" + group].append(k)
        slices[row["lang"] + "/" + row["condition"]].append(k)
        if row["lang"] == "ru" and row["who"] != "подросток":
            slices["ru/adult"].append(k)
    return dict(slices)


def add_groups(result, before, after, labels, events):
    groups = result["groups"]
    total = groups["all"]["word_errors"]["words"]
    slices = baseline_slices(labels, events)
    for name, keys in slices.items():
        groups[name] = select17.summarize(before, after, keys, labels, total)
    for field in ("before", "after", "words"):
        count = sum(
            groups[k]["word_errors"][field]
            for k in ("baseline/late", "baseline/not_late")
            if k in groups
        )
        require(
            count == groups["all"]["word_errors"][field], "Incomplete boundary strata"
        )


def verify_metrics(result, metrics, field):
    groups = result["groups"]
    conditions = {
        name.removeprefix("cond/") for name in groups if name.startswith("cond/")
    }
    expected = {
        "ru",
        "en",
        "ru/adult",
        "ru/teen",
        "en_accented",
        "en_children",
        "kind/command",
        "kind/sentence",
    }
    expected.update(
        prefix + "/" + cond
        for cond in conditions
        for prefix in ("ru", "en", "cond")
        if prefix + "/" + cond in groups
    )
    require(metrics["wer"].keys() == expected, "Unexpected WER groups")
    for name, entry in metrics["wer"].items():
        g = groups[name.removeprefix("kind/")]
        errors = g["word_errors"]
        require(
            entry["n"] == g["empty_speech"]["n"]
            and entry["wer"] == round(errors[field] / errors["words"], 4),
            f"Wrong WER for {name}",
        )
    for kind in ("stop", "speechlab"):
        stats = metrics["keywords"][kind]
        positives = {
            group.removeprefix("cond/")
            for group, signals in result["commands"].items()
            if (group == "all" or group.startswith("cond/"))
            and signals[kind]["hits"]["n"]
        }
        require(
            stats["recall"].keys() == positives
            and stats["false_alarms"].keys()
            == stats["false_alarms_per_100_items"].keys()
            == conditions | {"all"},
            f"Unexpected {kind} groups",
        )
        for group, signals in result["commands"].items():
            if group != "all" and not group.startswith("cond/"):
                continue
            key = group.removeprefix("cond/")
            alarm = signals[kind]["false_alarms"]
            hit = signals[kind]["hits"]
            require(
                stats["false_alarms"][key]["count"] == alarm[field]
                and stats["false_alarms_per_100_items"][key]
                == round(alarm[field + "_per_100"], 2),
                f"Inconsistent {kind} false alarms in {group}",
            )
            if hit["n"]:
                recall = stats["recall"][key]
                require(
                    recall["n"] == hit["n"]
                    and recall["recall"] == round(hit[field] / hit["n"], 4),
                    f"Inconsistent {kind} recall in {group}",
                )


def paired(labels, scorer, first, second, *, baseline):
    a, _, old = first
    b, _, new = second
    source, events, _ = baseline
    require(
        "context20" not in source.run.metadata["settings"], "Expected baseline control"
    )
    subset = {k: labels[k] for k in sorted(a.clips)}
    require(
        Counter(r["kind"] for r in subset.values()) == rescue18.COUNTS
        and sum(v.words for v in a.clips.values()) == 969,
        "Incorrect dev composition",
    )
    result = compare19.audit(a, b, subset, scorer)
    add_groups(result, a.run, b.run, subset, events)
    verify_metrics(result, old, "before")
    verify_metrics(result, new, "after")
    result["boundary_source"] = {
        "variant": "control",
        "events_sha256": source.run.metadata["sha256"]["events.json"],
    }
    return result


def compare(task, control, candidate):
    labels, scorer = dev.reference(task)
    before = study(control, labels, scorer, control=True)
    after = study(candidate, labels, scorer, control=False)
    return paired(labels, scorer, before, after, baseline=before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task", "control", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        save_json(args.out, compare(args.task, args.control, args.candidate))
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
