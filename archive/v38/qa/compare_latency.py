"""Compare complete v14+ latency exports on the original dev holdout or test split."""

import argparse
import csv
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .check_timeline import INPUTS, distribution, profile_check
    from .compare_dev import DEV_LABELS, unique
    from .verify_results import check_latency, keyed, require, sha, source, timestamp
else:
    from check_timeline import INPUTS, distribution, profile_check
    from compare_dev import DEV_LABELS, unique
    from verify_results import check_latency, keyed, require, sha, source, timestamp


LABELS = {
    "dev": (DEV_LABELS, 162),
    "test": ("a8a702cdf7d5393523b21ded4a82cca4b07b804082b353f374bad1f1c0880369", 507),
}


@dataclass(frozen=True)
class Record:
    eos: float | None
    text: float | None
    transcript: str
    lang: str

    @property
    def cut(self):
        return self.eos is not None and self.eos < -0.1

    @property
    def on_time(self):
        return (
            self.text is not None and 0 <= round(self.text, 9) <= 0.4 and not self.cut
        )


def measure(row, end):
    eos = timestamp(row["eos_s"]) if row["eos_s"] else None
    text = timestamp(row["text_s"]) if row["text_s"] else None
    require(
        bool(row["text"].strip()) == (text is not None), "Text and timestamp disagree"
    )
    require(
        text is None or (eos is not None and eos <= text),
        "Text before or without endpoint",
    )
    return Record(
        None if eos is None else eos - end,
        None if text is None else text - end,
        row["text"],
        row["lang"],
    )


def validate(part, labels, rows, profile, metrics):
    profile_check(part, rows, profile)
    total = INPUTS[part][0]
    require(
        metrics["n_labels"] == metrics["n_pred"] == total and metrics["missing"] == 0,
        "Incomplete prediction coverage",
    )
    result = {}
    for key, pred in rows.items():
        ref = labels[key]
        require(ref["split"] == part, "Unexpected reference split")
        eligible = ref["addressed"] == "yes" and bool(ref["speech_end_s"])
        record = measure(pred, timestamp(ref["speech_end_s"]) if eligible else 0)
        if eligible:
            result[key] = record
    require(len(result) == LABELS[part][1], "Unexpected number of addressed clips")
    endpoint = metrics["endpoint"]
    for field in ("eos", "text"):
        values = [x for r in result.values() if (x := getattr(r, field)) is not None]
        check_latency(
            values,
            endpoint[field + "_n"],
            endpoint[field + "_p50_s"],
            endpoint[field + "_p90_s"],
        )
    require(
        sum(r.cut for r in result.values()) == endpoint["cut_early_over_0.1s"],
        "Early cut count mismatch",
    )
    return result


def read_run(part, path, labels):
    names = (
        ("predictions.csv", "profile.json", "metrics.json")
        if part == "dev"
        else ("predictions_x86.csv", "test_profile.json", "metrics_x86.json")
    )
    with source(path) as get:
        raw, settings, scores = map(get, names)
        if part == "test":
            diagnostics = json.loads(get("diagnostics.json"), object_pairs_hook=unique)
            require(
                diagnostics["predictions_sha256"] == sha(raw),
                "Prediction checksum mismatch",
            )
    rows = keyed(raw, ("eos_s", "text_s", "text", "lang"))
    profile = json.loads(settings, object_pairs_hook=unique)
    metrics = json.loads(scores, object_pairs_hook=unique)
    measured = validate(part, labels, rows, profile, metrics)
    fields = (
        "profile",
        "hardware",
        "timing",
        "interrupt",
        "recovery",
        "cleanup",
        "audio_s",
        "rtf",
        "input_blocks",
        "queue_ms",
        "front_ms",
        "front_with_queue_ms",
        "front_over_50_ms",
        "endpoint_ms",
        "preview_mode",
        "duplex_mode",
        "presence_mode",
    )
    hardware = profile["hardware"]
    require(
        hardware["cpu"] and hardware["machine"] and hardware["affinity"],
        "Missing hardware identity",
    )
    fields += tuple(
        k for k in ("wall_s", "cpu_s", "cores_busy", "release_counts") if k in profile
    )
    fields += tuple(
        k
        for k in sorted(profile)
        if k not in fields and isinstance(profile[k], (bool, str))
    )
    meta = {
        "profile": {k: profile[k] for k in fields},
        "sha256": {
            k: sha(data) for k, data in zip(names, (raw, settings, scores), strict=True)
        },
    }
    return measured, meta


def shift(before, after):
    a = distribution(before)
    b = distribution(after)
    return {
        "before_ms": a,
        "after_ms": b,
        "change_p90_ms": round(b["p90"] - a["p90"], 6) if before and after else None,
    }


def pairs(values):
    before = [a for a, _ in values]
    after = [b for _, b in values]
    delta = [round(b - a, 9) for a, b in values]
    return {
        "n": len(values),
        **shift(before, after),
        "paired_delta_ms": distribution(delta),
        "faster": sum(x < 0 for x in delta),
        "unchanged": sum(x == 0 for x in delta),
        "slower": sum(x > 0 for x in delta),
    }


def compare_field(group, field):
    all_pairs = [(getattr(a, field), getattr(b, field)) for a, b in group]
    old = [a for a, _ in all_pairs if a is not None]
    new = [b for _, b in all_pairs if b is not None]
    shared = [(a, b) for a, b in all_pairs if a is not None and b is not None]
    lost = [a for a, b in all_pairs if a is not None and b is None]
    gained = [b for a, b in all_pairs if b is not None and a is None]
    return {
        "all": shift(old, new),
        "paired": pairs(shared),
        "coverage_before": round(len(old) / len(group), 6),
        "coverage_after": round(len(new) / len(group), 6),
        "missing_before": len(group) - len(old),
        "missing_after": len(group) - len(new),
        "missing_both": len(group) - len(shared) - len(lost) - len(gained),
        "lost_ms": distribution(lost),
        "gained_ms": distribution(gained),
    }


def compare_records(before, after):
    require(before.keys() == after.keys() and before, "Unpaired records")
    group = [(a, after[k]) for k, a in before.items()]
    common = [(a, b) for a, b in group if a.text is not None and b.text is not None]
    stable = [
        (a, b)
        for a, b in common
        if not a.cut and not b.cut and (a.transcript, a.lang) == (b.transcript, b.lang)
    ]
    same_endpoint = [
        (a, b) for a, b in group if a.eos is not None and b.eos is not None
    ]

    def count_transition(pairs, flag):
        return {
            "n": len(pairs),
            "before": sum(flag(a) for a, _ in pairs),
            "after": sum(flag(b) for _, b in pairs),
            "added": sum(not flag(a) and flag(b) for a, b in pairs),
            "removed": sum(flag(a) and not flag(b) for a, b in pairs),
        }

    on_time = count_transition(group, lambda x: x.on_time)
    on_time.update(
        rate_before=round(on_time["before"] / len(group), 6),
        rate_after=round(on_time["after"] / len(group), 6),
    )
    return {
        "eligible": len(group),
        "eos": compare_field(group, "eos"),
        "text": compare_field(group, "text"),
        "early_cuts_paired": count_transition(same_endpoint, lambda x: x.cut),
        "early_cuts_all": count_transition(group, lambda x: x.cut),
        "text_in_400ms_no_cut": on_time,
        "changed_text_or_language": sum(
            (a.transcript, a.lang) != (b.transcript, b.lang) for a, b in common
        ),
        "stable_output_no_cut": {
            "text": pairs([(a.text, b.text) for a, b in stable]),
            "eos": pairs([(a.eos, b.eos) for a, b in stable]),
            "after_eos": pairs([(a.text - a.eos, b.text - b.eos) for a, b in stable]),
        },
    }


def compare(part, baseline, candidate, task):
    raw = (task / f"data/{part}/labels.csv").read_bytes()
    require(sha(raw) == LABELS[part][0], "Unexpected reference file")
    labels = keyed(raw, ("split", "addressed", "speech_end_s"))
    before, one = read_run(part, baseline, labels)
    after, two = read_run(part, candidate, labels)
    first, second = [side["profile"]["hardware"] for side in (one, two)]
    return {
        "same_cpu_and_affinity": all(
            first[k] == second[k] for k in ("cpu", "machine", "affinity")
        ),
        "split": part,
        "ids_sha256": INPUTS[part][1],
        "labels_sha256": sha(raw),
        "baseline": one,
        "candidate": two,
        **compare_records(before, after),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=LABELS)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.part, args.baseline, args.candidate, args.task)
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    except (
        csv.Error,
        KeyError,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        zipfile.BadZipFile,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
