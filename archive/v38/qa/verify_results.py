"""Audit SpeechLab prediction and session exports without importing the recognizer."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

STOP = {"stop", "стой", "стоп", "хватит"}
SESSION_FILES = ("my_session_1.csv", "my_session_2.csv")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def source(path, variant=""):
    path = Path(path)
    require(variant in ("", "boost", "active"), "Unknown variant")
    if path.is_dir():
        yield lambda name: (path / variant / name).read_bytes()
        return
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate ZIP member")
        roots = [
            PurePosixPath(name).parent
            for name in names
            if PurePosixPath(name).name == "predictions_x86.csv"
        ]
        require(roots, "Missing predictions_x86.csv")
        root = min(roots, key=lambda p: len(p.parts))
        require(
            all(p in (root, root / "boost", root / "active") for p in roots),
            "Ambiguous archive",
        )
        yield lambda name: archive.read(str(root / variant / name))


def rows(data, required):
    reader = csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True
    )
    names = reader.fieldnames or []
    require(
        len(names) == len(set(names)) and set(required) <= set(names), "Bad CSV header"
    )
    for row in reader:
        require(
            None not in row and None not in row.values(), f"Bad row {reader.line_num}"
        )
        yield row


def keyed(data, required):
    result = {}
    for row in rows(data, ("id", *required)):
        key = row["id"]
        require(key.strip() and key not in result, f"Bad or duplicate id {key!r}")
        result[key] = row
    return result


def timestamp(value):
    t = float(value)
    require(math.isfinite(t) and t >= 0, f"Bad timestamp {value!r}")
    return t


def tokens(value):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", value.lower())


def stop(row):
    if row["keywords"].strip():
        return any(
            words[0] in STOP
            for words in map(tokens, row["keywords"].split(";"))
            if words
        )
    return bool(STOP.intersection(tokens(row["text"])))


def read_reference(task, name):
    if task.is_dir():
        return (task / name).read_bytes()
    with zipfile.ZipFile(task) as archive:
        return archive.read("speechlab-speech-test/" + name)


def check_latency(values, n, p50, p90):
    values = sorted(values)
    require(len(values) == n, "Latency coverage mismatch")
    for quantile, expected in ((0.5, p50), (0.9, p90)):
        if not values:
            require(expected is None, "Unexpected latency for empty group")
            continue
        pos = quantile * (n - 1)
        low, high = math.floor(pos), math.ceil(pos)
        actual = values[low] + (pos - low) * (values[high] - values[low])
        require(math.isclose(actual, expected, abs_tol=1e-8), "Latency mismatch")


def check_delays(labels, predictions, stats, endpoint):
    stop_delays = []
    for key, event in stats["events"].items():
        label = labels[key]
        if (
            label["keyword"] in STOP
            and label["speech_end_s"]
            and event["keyword_s"] is not None
        ):
            delay = event["keyword_s"] - timestamp(label["speech_end_s"])
            event["after_reference_end_s"] = round(delay, 6)
            stop_delays.append(delay)
    check_latency(stop_delays, **stats["latency_s"])
    for kind in ("eos", "text"):
        field = kind + "_s"
        delays = [
            timestamp(predictions[key][field]) - timestamp(label["speech_end_s"])
            for key, label in labels.items()
            if label["addressed"] == "yes"
            and label["speech_end_s"]
            and predictions[key][field]
        ]
        check_latency(
            delays,
            endpoint[kind + "_n"],
            endpoint[kind + "_p50_s"],
            endpoint[kind + "_p90_s"],
        )
        if kind == "eos":
            require(
                sum(t < -0.1 for t in delays) == endpoint["cut_early_over_0.1s"],
                "Early cut count mismatch",
            )


def timing(predictions):
    events = {}
    inversions, untimed = [], []
    for key, row in sorted(predictions.items()):
        kw, eos, text = [
            timestamp(row[k]) if row[k] else None
            for k in ("keyword_s", "eos_s", "text_s")
        ]
        if text is not None and eos is not None and text < eos:
            inversions.append(key)
        if not stop(row):
            continue
        if kw is None:
            untimed.append(key)
        events[key] = {
            "keyword": row["keywords"],
            "keyword_s": kw,
            "eos_s": eos,
            "text_s": text,
        }
    counts = {}
    for field in ("eos_s", "text_s"):
        groups = {"before": 0, "equal": 0, "after": 0, "unknown": 0}
        for event in events.values():
            a, b = event["keyword_s"], event[field]
            if a is None or b is None:
                groups["unknown"] += 1
            else:
                groups["before" if a < b else "after" if a > b else "equal"] += 1
        counts[field] = groups
    return {
        "n": len(events),
        "keyword_vs": counts,
        "events": events,
        "untimed_stop_ids": untimed,
        "text_before_eos_ids": inversions,
    }


def check_clips(predictions, metrics, diag, labels=None):
    total = len(predictions)
    require(
        total == metrics["n_pred"] == metrics["n_labels"] and metrics["missing"] == 0,
        "Prediction coverage mismatch",
    )
    stats = timing(predictions)
    clips = diag["clips"]
    official = metrics["keywords"]["stop"]
    all_stop = official["recall"]["all"]
    hits = round(all_stop["recall"] * all_stop["n"])
    false = official["false_alarms"]["all"]["count"]
    require(
        all_stop["n"] == clips["positive"] == total - clips["negative"]
        and hits == clips.get("hits", 0)
        and false == clips.get("false_alarms", 0)
        and hits + false == stats["n"],
        "Inconsistent stop counts",
    )
    stats.update(
        hits=hits,
        false_alarms=false,
        positive=all_stop["n"],
        echo80=official["recall"]["echo80"],
        latency_s=official["latency_after_word_end_s"],
    )
    if labels is not None:
        require(predictions.keys() == labels.keys(), "Test label ID mismatch")
        events = set(stats["events"])
        expected = {key for key, r in labels.items() if r["keyword"] in STOP}
        echo = {key for key in expected if labels[key]["condition"] == "echo80"}
        require(
            len(events & expected) == hits
            and len(expected) == all_stop["n"]
            and len(echo) == stats["echo80"]["n"]
            and len(events & echo) == round(stats["echo80"]["recall"] * len(echo)),
            "Reference and reported stop scores disagree",
        )
        for name, ids in (("hit", events & expected), ("false", events - expected)):
            recorded = [stats["events"][key] for key in ids]
            for field in ("eos_s", "text_s"):
                valid = [
                    e
                    for e in recorded
                    if e["keyword_s"] is not None and e[field] is not None
                ]
                stats[name + "_vs_" + field] = {
                    "n": len(valid),
                    "before": sum(e["keyword_s"] < e[field] for e in valid),
                    "equal": sum(e["keyword_s"] == e[field] for e in valid),
                }
        stats.update(
            false_alarm_ids=sorted(events - expected),
            missed_ids=sorted(expected - events),
            missed_echo80_ids=sorted(echo - events),
        )
    return stats


def intervals(data):
    for row in rows(data, ("start_s", "end_s", "text")):
        a, b = timestamp(row["start_s"]), timestamp(row["end_s"])
        require(a < b, "Nonpositive session interval")
        if row.get("who", "").strip() != "robot" and tokens(row["text"]):
            yield a, b


def missing_turns(references, hypotheses):
    taken = set()
    for a, b in hypotheses:
        scores = [min(b, end + 1) - max(a, start - 1) for start, end, _ in references]
        if scores and max(scores) > 0:
            taken.add(scores.index(max(scores)))
    return [i for i in range(len(references)) if i not in taken]


def no_nearby(refs, missing, hypotheses):
    return sum(
        not any(a < refs[i][1] + 1 and b > refs[i][0] - 1 for a, b in hypotheses)
        for i in missing
    )


def live_check(get, task):
    sessions = {name: get(name) for name in SESSION_FILES}
    files = {name: sha(data) for name, data in sessions.items()}
    history = json.loads(get("live_comparison.json"))
    matches = [item for item in history.values() if item["files"] == files]
    require(
        matches and all(m == matches[0] for m in matches), "Inconsistent live hashes"
    )
    live = matches[0]
    detail = {}
    require(set(live["sessions"]) == {"1", "2"}, "Missing session")
    for num, name in enumerate(SESSION_FILES, 1):
        info = live["sessions"][str(num)]
        hypotheses = list(intervals(sessions[name]))
        for group in ("aligned", "overlap"):
            counts = info[group]
            require(
                counts["errors"]
                == sum(counts[k] for k in ("replacements", "deletions", "insertions"))
                and 0
                <= counts["silent_words"]
                <= counts["deletions"]
                <= counts["words"]
                and 0 <= counts["silent_files"] <= info["turns"],
                "Bad live breakdown",
            )
        item = {
            "predictions": len(hypotheses),
            "turns": info["turns"],
            "unmatched": info["aligned"]["silent_files"],
            "unmatched_overlap": info["overlap"]["silent_files"],
        }
        if task:
            data = read_reference(task, f"live/session_{num}/reference.csv")
            refs = [
                (
                    timestamp(r["start_s"]),
                    timestamp(r["end_s"]),
                    r["over_robot_speech"] == "yes",
                )
                for r in rows(data, ("start_s", "end_s", "who", "over_robot_speech"))
                if r["who"] == "human"
            ]
            missing = missing_turns(refs, hypotheses)
            require(
                len(refs) == info["turns"]
                and len(missing) == item["unmatched"]
                and sum(refs[i][2] for i in missing) == item["unmatched_overlap"],
                f"Session {num} reference mismatch",
            )
            over = [i for i in missing if refs[i][2]]
            item["no_candidate_in_window"] = no_nearby(refs, missing, hypotheses)
            item["no_candidate_in_overlap_window"] = no_nearby(refs, over, hypotheses)
            item["unmatched_human_turns_1based"] = [i + 1 for i in missing]
            item["overlap_human_turns_1based"] = [
                i + 1 for i, t in enumerate(refs) if t[2]
            ]
        detail[str(num)] = item

    values = live["sessions"].values()
    outside = sum(s["outside"] for s in values)
    require(outside == live["outside"], "Wrong unassigned word count")
    result = {
        "sessions": detail,
        "files": files,
        "outside": outside,
        "turns": sum(s["turns"] for s in values),
    }
    for group, denominator, numerator, extra in [
        ("aligned", "n", "err", outside),
        ("overlap", "on", "oerr", 0),
    ]:
        totals = {
            k: sum(s[group][k] for s in values)
            for k in ("words", "errors", "silent_files", "silent_words")
        }
        totals["errors"] += extra
        require(
            totals["words"] == live["official"][denominator]
            and totals["errors"] == live["official"][numerator],
            "Live totals mismatch",
        )
        totals["wer"] = totals["errors"] / totals["words"]
        result[group] = totals
    result["rates"] = live["rates"]
    require(
        result["rates"]["wer"] == result["aligned"]["wer"]
        and result["rates"]["over"] == result["overlap"]["wer"],
        "Live WER mismatch",
    )
    return result


def rescore(get, task):
    hashes = {
        "metrics.py": "2bdf845b61ea55a73b40989da2f8fbbe0b1e2badb3786cbe608aea6b19da94f7",
        "live_metrics.py": "468937ae7615c0d1188c22160f96c6fbd185d2661dddfccccc6e158b3aadd487",
    }
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for name, digest in hashes.items():
            body = read_reference(task, name)
            require(sha(body) == digest, f"Unexpected scorer: {name}")
            (root / name).write_bytes(body)
        for i in ("1", "2"):
            folder = root / "live" / f"session_{i}"
            folder.mkdir(parents=True)
            for name in ("reference.csv", "robot_log.csv", "robot_asr.csv"):
                (folder / name).write_bytes(
                    read_reference(task, f"live/session_{i}/{name}")
                )
        (root / "labels.csv").write_bytes(read_reference(task, "data/test/labels.csv"))
        for name in ("predictions_x86.csv", *SESSION_FILES):
            (root / name).write_bytes(get(name))
        commands = {
            "metrics_x86.txt": [
                "metrics.py",
                "labels.csv",
                "predictions_x86.csv",
                "--json",
                "out.json",
            ],
            "live_metrics.txt": ["live_metrics.py", *SESSION_FILES],
        }
        for output, args in commands.items():
            run = subprocess.run(
                [sys.executable, "-I", "-B", "-S", "-X", "utf8", *args],
                cwd=root,
                capture_output=True,
                check=True,
                timeout=60,
                encoding="utf-8",
            )
            require(
                run.stdout.strip()
                == get(output).decode("utf-8-sig").replace("\r\n", "\n").strip(),
                f"Official output mismatch: {output}",
            )
        require(
            json.loads((root / "out.json").read_bytes())
            == json.loads(get("metrics_x86.json")),
            "Official JSON mismatch",
        )


def audit(path, variant="", task=None, run_scorers=False):
    with source(path, variant) as get:
        raw = get("predictions_x86.csv")
        diag = json.loads(get("diagnostics.json"))
        require(sha(raw) == diag["predictions_sha256"], "Prediction digest mismatch")
        predictions = keyed(raw, ("text", "keywords", "keyword_s", "eos_s", "text_s"))
        labels = (
            keyed(
                read_reference(task, "data/test/labels.csv"),
                ("keyword", "condition", "addressed", "speech_end_s"),
            )
            if task
            else None
        )
        metrics = json.loads(get("metrics_x86.json"))
        report = {
            "input": Path(path).name,
            "variant": variant or "default",
            "prediction_sha256": sha(raw),
            "coverage": len(predictions),
            "references_checked": bool(task),
            "stop": check_clips(predictions, metrics, diag, labels),
            "live": live_check(get, task),
            "summary": metrics["summary"],
        }
        if task:
            check_delays(labels, predictions, report["stop"], metrics["endpoint"])
        if run_scorers:
            require(task is not None, "--rescore requires --task")
            rescore(get, task)
        report["official_metrics_reproduced"] = run_scorers
    return report, predictions


def compare(old, new):
    a, left = old
    b, right = new
    require(left.keys() == right.keys(), "Different test IDs")
    ea, eb = (report["stop"]["events"] for report in (a, b))
    shared = ea.keys() & eb.keys()
    delta = {
        "added_event_ids": sorted(eb.keys() - ea.keys()),
        "removed_event_ids": sorted(ea.keys() - eb.keys()),
        "rewritten_event_ids": sorted(
            k for k in shared if ea[k]["keyword"] != eb[k]["keyword"]
        ),
        "changed_texts": sum(
            row["text"] != right[k]["text"] for k, row in left.items()
        ),
        "changed_words_outside": b["live"]["outside"] - a["live"]["outside"],
    }
    for group in ("aligned", "overlap"):
        before, after = a["live"][group], b["live"][group]
        require(before["words"] == after["words"], "Different live word totals")
        delta[group] = {
            k: after[k] - before[k] for k in ("errors", "silent_files", "silent_words")
        }
    if a["references_checked"] and b["references_checked"]:
        changes = {}
        for i in ("1", "2"):
            prev, curr = [
                set(report["live"]["sessions"][i]["unmatched_human_turns_1based"])
                for report in (a, b)
            ]
            changes[i] = {
                "newly_unmatched": sorted(curr - prev),
                "recovered": sorted(prev - curr),
            }
        delta["live_turns"] = changes
    require(a["summary"].keys() == b["summary"].keys(), "Different test metrics")
    delta["test_metrics"] = {
        label: round(b["summary"][label]["value"] - value["value"], 9)
        for label, value in a["summary"].items()
        if value["value"] is not None and b["summary"][label]["value"] is not None
    }
    delta["live_rates"] = {
        key: round(value - a["live"]["rates"][key], 9)
        for key, value in b["live"]["rates"].items()
    }
    return delta


def aggregate(report):
    if isinstance(report, dict):
        return {
            key: aggregate(value) for key, value in report.items() if key != "events"
        }
    if isinstance(report, list):
        return len(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument(
        "--active", action="store_true", help="Use active/ in candidate"
    )
    parser.add_argument("--boost", action="store_true", help="Use boost/ in baseline")
    parser.add_argument(
        "--details", action="store_true", help="Include local event IDs and timestamps"
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Rerun verified official metrics on exported CSVs",
    )
    parser.add_argument(
        "--task", type=Path, help="Task directory or speech-input.zip"
    )
    args = parser.parse_args()
    if args.active and not args.candidate:
        parser.error("--active needs a candidate archive")
    try:
        baseline = audit(
            args.baseline, "boost" if args.boost else "", args.task, args.rescore
        )
        result = {"baseline": baseline[0]}
        if args.candidate:
            candidate = audit(
                args.candidate,
                "active" if args.active else "",
                task=args.task,
                run_scorers=args.rescore,
            )
            result.update(candidate=candidate[0], delta=compare(baseline, candidate))
    except (
        ValueError,
        KeyError,
        OSError,
        csv.Error,
        zipfile.BadZipFile,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))
    if not args.details:
        result = aggregate(result)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
