"""Validate saved v14 timelines without audio, labels or recognizer imports."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

if __package__:
    from .compare_dev import DEV, check_split, read, require
else:
    from compare_dev import DEV, check_split, read, require


INPUTS = {
    "dev": (214, DEV, 44287, 883.624875),
    "test": (
        698,
        "b97ba4a17e34957aeb6a85f49a99a338de6fe0203b1cbbbc06fb0fc80a4da802",
        155989,
        3112.7179375,
    ),
    "live": (
        2,
        "b598b3a62a3f7cedb17e66d1cb31d53dffeebaf5c07e2c60d5e31971936fd35e",
        157676,
        3153.4963125,
    ),
}
BRANCHES = {"primary", "sentence", "recovered", "unconfirmed"}
EVIDENCE_KEYS = {
    "acoustic",
    "checked_early",
    "partial",
    "source",
    "confirmed",
    "issued_s",
}
QUANTILES = {"p50": 0.5, "p90": 0.9, "p99": 0.99, "max": 1.0}


def seconds(record, field):
    value = record[field]
    require(
        type(value) in (float, int) and math.isfinite(value) and value >= 0,
        f"Invalid {field}",
    )
    return value


def distribution(values):
    ordered = sorted(values)
    result = {"n": len(ordered)}
    if ordered:
        for name, q in QUANTILES.items():
            pos = q * (len(ordered) - 1)
            lo, hi = math.floor(pos), math.ceil(pos)
            result[name] = round(
                1000 * (ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)), 6
            )
    return result


def profile_check(part, events, profile):
    n, digest, blocks, duration = INPUTS[part]
    require(isinstance(events, dict), "Expected a mapping of recordings to traces")
    check_split(events, n, digest)
    if part == "dev":
        require(profile["split_sha256"] == digest, "Unexpected dev profile")
    require(
        type(profile["input_blocks"]) is int
        and profile["input_blocks"] == blocks
        and abs(seconds(profile, "audio_s") - duration) < 1e-6,
        "Input duration or block count mismatch",
    )
    over = profile["front_over_50_ms"]
    require(type(over) is int and 0 <= over <= blocks, "Invalid late block count")
    for group in ("queue_ms", "front_ms", "front_with_queue_ms"):
        values = [seconds(profile[group], q) for q in QUANTILES]
        require(values == sorted(values), f"Unordered {group} quantiles")
    for q in QUANTILES:
        current = profile["front_with_queue_ms"][q]
        require(
            current + 2e-6 >= max(profile["front_ms"][q], profile["queue_ms"][q] + 20),
            "Impossible combined front-end quantile",
        )
    last = profile["front_with_queue_ms"]["max"]
    require(
        (over == 0 and last <= 50) or (over > 0 and last >= 50),
        "Inconsistent late block count",
    )


def inspect_segment(row, final):
    branch = row["branch"]
    require(branch in BRANCHES, "Unexpected segment type")
    opened, last, received, base, decision = [
        seconds(row, k)
        for k in (
            "opened_s",
            "last_active_s",
            "input_s",
            "processing_start_s",
            "decision_s",
        )
    ]
    require(
        opened <= last <= received <= base <= decision, "Out-of-order segment times"
    )
    require(
        seconds(row, "start_s") <= seconds(row, "end_s") <= last,
        "Invalid trimmed interval",
    )
    eof = row.get("endpoint") == "eof" or (branch == "unconfirmed" and base == decision)
    require(not eof or (final and base == decision), "Invalid EOF position or decision")
    if row["issued_s"] is not None:
        seconds(row, "issued_s")
    if branch == "unconfirmed":
        require(
            row["discarded"] == "unconfirmed"
            and row["decode_started_s"] is None
            and row["decode_finished_s"] is None,
            "Unconfirmed segment has a decode",
        )
        if row["issued_s"] is None:
            require(
                "text_s" not in row and "eos_s" not in row,
                "Bare unconfirmed segment has output",
            )
            return eof, decision
    else:
        require(
            row["endpoint"]
            in {
                "eof",
                "pause",
                "short",
                "limit",
                "brief",
                "adaptive",
                "agreement",
                "release",
                "focus",
                "learned30",
            },
            "Invalid endpoint reason",
        )
        require(
            decision
            <= seconds(row, "decode_started_s")
            <= seconds(row, "decode_finished_s")
            <= seconds(row, "text_s"),
            "Invalid decode interval",
        )
    require(
        seconds(row, "eos_s") == decision <= seconds(row, "text_s"),
        "Inconsistent output timestamps",
    )
    require(row["issued_s"] is None or row["issued_s"] <= row["text_s"], "Late command")
    return eof, row["text_s"]


def verify(part, events, profile):
    profile_check(part, events, profile)
    kinds = Counter()
    decode, waiting, eof_ready = [], [], []
    evidence_only = 0
    for sequence in events.values():
        require(isinstance(sequence, list), "Expected a list per recording")
        prior_input = -1
        prior_finish = 0
        for index, row in enumerate(sequence):
            require(isinstance(row, dict), "Bad event")
            if "branch" not in row:
                require(
                    row.keys() == EVIDENCE_KEYS and row["acoustic"],
                    "Bad unsegmented evidence",
                )
                evidence_only += 1
                continue
            eof, finish = inspect_segment(row, index == len(sequence) - 1)
            require(
                row["opened_s"] > prior_input
                and row["processing_start_s"] >= prior_finish,
                "Overlapping segment processing or reversed stream",
            )
            prior_input, prior_finish = row["input_s"], finish
            kinds[row["branch"]] += 1
            if row["decode_started_s"] is not None:
                decode.append(row["decode_finished_s"] - row["decode_started_s"])
            elapsed = row["processing_start_s"] - row["input_s"]
            if eof:
                eof_ready.append(elapsed)
            else:
                require(
                    elapsed * 1000 <= profile["queue_ms"]["max"] + 1e-6,
                    "Endpoint wait exceeds maximum block wait",
                )
                waiting.append(elapsed)
    require(decode, "No decoded segments")
    if profile.get("presence_model"):
        counts = profile["presence_counts"]
        require(
            all(type(v) is int and v >= 0 for v in counts.values())
            and sum(counts.values()) == len(decode),
            "Incomplete decode trace",
        )
    return {
        "part": part,
        "recordings": len(events),
        "segments": sum(kinds.values()),
        "branches": dict(sorted(kinds.items())),
        "evidence_only": evidence_only,
        "decoding_ms": distribution(decode),
        "final_block_queue_ms": distribution(waiting),
        "eof_ready_delay_ms": distribution(eof_ready),
        "profile": {
            k: profile[k]
            for k in (
                "input_blocks",
                "audio_s",
                "queue_ms",
                "front_ms",
                "front_with_queue_ms",
                "front_over_50_ms",
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=INPUTS)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prefix = "" if args.part == "dev" else args.part + "_"
    try:
        events, profile = [
            read(args.directory / f"{prefix}{name}.json")
            for name in ("events", "profile")
        ]
        result = verify(args.part, events, profile)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
