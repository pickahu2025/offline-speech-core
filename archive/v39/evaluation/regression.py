"""Paired checks on content and input boundaries. Wall time is reported separately."""

from __future__ import annotations

import json
from pathlib import Path

from .data import checked, keyed, load_csv
from .performance import distribution
from .timeline import verify_trace

BASELINE = {
    "events.json": "0e9c2687209e9fea4f2f2d5d46c166debeed34ed3b2c0fee7af37228721d5b8a",
    "metrics.json": "34c6d6636f4deb2e5bf824a06e0f39196af186982742904985efce5372b73b05",
    "predictions.csv": "1832a89e957d59c796d51176b35857602f4203d3a42ba666657ae64178c6b6bd",
    "profile.json": "05ef7eae55ebaa485b5ff12c5b873d431f7bdbe5ddb4704114100bf1b48d8245",
    "quality.json": "32e1b26d52d1b39b57b1b7c13f2c4eccae2eb3fb50918fe8b74da019f61cafdb",
}
CONTENT = ("text", "keywords", "lang", "addressed", "age_group")
BOUNDARIES = (
    "opened_s",
    "last_active_s",
    "held_at_s",
    "input_s",
    "start_s",
    "end_s",
    "endpoint",
    "branch",
    "resumed_after_hold",
    "omitted_pause_samples",
    "carried_frames",
)
SEGMENT = ("human_text", "lang", "address_hidden", "discarded")
STOP = ("source", "confirmed")


def load(folder: Path) -> tuple[dict, dict, dict]:
    if (folder / "events.jsonl").is_file():
        rows = load_csv((folder / "predictions.csv").read_bytes())
        with (folder / "events.jsonl").open(encoding="utf-8") as f:
            traces = {
                k: r["events"] for k, r in keyed(json.loads(line) for line in f).items()
            }
        perf = json.loads((folder / "performance.json").read_bytes())
        return rows, traces, perf
    raw = {k: checked(folder / k, pin) for k, pin in BASELINE.items()}
    profiles = json.loads(raw["profile.json"])["shards"]
    return (
        load_csv(raw["predictions.csv"]),
        json.loads(raw["events.json"]),
        {
            "realtime": True,
            "max_worker_peak_mib": max(s["hardware"]["peak_mib"] for s in profiles),
            "workers": len(profiles),
            "cores_realtime": sum(s["cpu_s"] for s in profiles)
            / sum(s["audio_s"] for s in profiles),
            "endpoint": json.loads(raw["metrics.json"])["endpoint"],
        },
    )


def signatures(events: list, fields: tuple[str, ...]) -> list:
    return [tuple(e.get(f) for f in fields) for e in events]


def compare(before: dict, ref: dict, after: dict, events: dict) -> dict:
    if not before or not before.keys() == after.keys() == ref.keys() == events.keys():
        raise ValueError("Mismatched recording or event IDs")
    groups: dict[str, list[str]] = {
        **{k: [] for k in CONTENT},
        "segments": [],
        "boundaries": [],
        "stop_evidence": [],
        "segment_content": [],
        "decoder_route": [],
    }
    for key, a in sorted(before.items()):
        b = after[key]
        for field in CONTENT:
            if a[field] != b[field]:
                groups[field].append(key)
        left, right = ref[key], events[key]
        if len(left) != len(right):
            groups["segments"].append(key)
        for name, fields in [
            ("boundaries", BOUNDARIES),
            ("segment_content", SEGMENT),
            ("stop_evidence", STOP),
        ]:
            if signatures(left, fields) != signatures(right, fields):
                groups[name].append(key)

        def routes(items: list) -> list:
            return [e.get("route", {}).get("source") for e in items]

        if routes(left) != routes(right):
            groups["decoder_route"].append(key)
    return {
        "items": len(before),
        "segments_before": sum(map(len, ref.values())),
        "segments_after": sum(map(len, events.values())),
        "equivalent": not any(groups.values()),
        "differences": groups,
    }


def paired_clock(a: dict[str, float], b: dict[str, float]) -> dict:
    both = sorted(a.keys() & b.keys())
    delta = [round(b[k] - a[k], 12) for k in both]
    return {
        "n": len(both),
        "lost": len(a.keys() - b.keys()),
        "gained": len(b.keys() - a.keys()),
        "faster": sum(d < 0 for d in delta),
        "slower": sum(d > 0 for d in delta),
        "tied": sum(d == 0 for d in delta),
        "delta_s": distribution(delta),
    }


def paired(folder: Path, output: Path) -> dict:
    before, ref, initial = load(folder)
    after, events, current = load(output)
    result = compare(before, ref, after, events)
    if initial["realtime"] and current["realtime"]:
        for key in before:
            verify_trace(before[key], ref[key])
            verify_trace(after[key], events[key])
        result["clocks"] = {}
        for field in ("eos_s", "text_s", "keyword_s"):
            samples = [
                {k: float(row[field]) for k, row in group.items() if row[field]}
                for group in (before, after)
            ]
            result["clocks"][field] = paired_clock(*samples)
    keys = ("max_worker_peak_mib", "cores_realtime", "workers", "realtime")

    def summarize(report: dict) -> dict:
        values = {key: report[key] for key in keys}
        for name in ("text_p90_s", "eos_p90_s"):
            values[name] = report["endpoint"].get(name) if report["realtime"] else None
        return values

    result["before"] = summarize(initial)
    result["after"] = summarize(current)
    return result
