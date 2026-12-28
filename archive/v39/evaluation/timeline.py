"""Verify that the published result corresponds to the actual final turn."""

from __future__ import annotations

import math
from collections import Counter

from speechlab.recognition.language_fallback import fallback

BRANCHES = {"primary", "sentence", "recovered", "unconfirmed"}


def require(test: object, message: str) -> None:
    if not test:
        raise ValueError(message)


def seconds(record: dict, field: str) -> float:
    value = record[field]
    require(
        type(value) in (float, int) and math.isfinite(value) and value >= 0,
        f"Invalid {field}",
    )
    return value


def inspect_segment(row: dict, final: bool) -> tuple[bool, float]:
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


def verify_trace(row: dict, trace: list[dict]) -> dict | None:
    require(isinstance(trace, list), "Bad event list")
    last_input = -1
    last_finish = 0.0
    visible = []
    turns = []
    issued = []
    confirmed: list[str] = []
    for i, event in enumerate(trace):
        words = event.get("confirmed")
        if not isinstance(words, list):
            raise ValueError("Missing keyword evidence")
        require(
            all(isinstance(w, str) and w.strip() and ";" not in w for w in words)
            and bool(words) == (event.get("issued_s") is not None),
            "Keyword evidence mismatch",
        )
        confirmed.extend(words)
        if event.get("issued_s") is not None:
            issued.append(event["issued_s"])
        if "branch" not in event:
            require(
                event.get("acoustic")
                and not event.get("human_text")
                and not event.get("issued_s"),
                "Unexpected unattached output",
            )
            continue
        _, finish = inspect_segment(event, i + 1 == len(trace))
        require(
            event["opened_s"] > last_input
            and event["processing_start_s"] >= last_finish,
            "Overlapping inputs or outputs",
        )
        last_input, last_finish = event["input_s"], finish
        if "eos_s" in event:
            turns.append(event)
        if event.get("human_text") and not event["address_hidden"]:
            visible.append(event)
    selected = visible or turns
    final = selected[-1] if selected else None
    expected_text = " ".join(e["human_text"] for e in visible)
    require(row["text"] == expected_text, "Final text mismatch")
    require(
        row["keywords"] == ";".join(dict.fromkeys(confirmed)),
        "Keyword sequence mismatch",
    )
    require(
        bool(row["keywords"]) == bool(issued)
        and (row["addressed"] == "yes") == bool(visible or issued),
        "Signal or address mismatch",
    )
    votes: Counter[str] = Counter()
    for event in visible:
        votes[event["lang"]] += len(event["human_text"])
    language = votes.most_common(1)[0][0] if votes else "none"
    expected = fallback({"text": expected_text, "lang": language}, trace)
    require(row["lang"] == expected["lang"], "Language mismatch")
    for field, t in (
        ("keyword_s", min(issued) if issued else None),
        ("eos_s", final["eos_s"] if final else None),
        ("text_s", visible[-1]["text_s"] if visible else None),
    ):
        require(
            (t is None and row[field] == "")
            or (
                t is not None and row[field] != "" and round(t, 5) == float(row[field])
            ),
            f"Clock mismatch: {field}",
        )
    return final
