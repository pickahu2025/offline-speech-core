from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .common import read_rows, save_json
from .diagnostics import summarize_events, timing_budget, timing_groups
from .synthesis import prompts

HASHES = {
    "metrics.py": "2bdf845b61ea55a73b40989da2f8fbbe0b1e2badb3786cbe608aea6b19da94f7",
    "live_metrics.py": "468937ae7615c0d1188c22160f96c6fbd185d2661dddfccccc6e158b3aadd487",
}


def official(task: Path, script: str, *args):
    for name, expected in HASHES.items():
        if hashlib.sha256((task / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the reviewed release")
    result = subprocess.run(
        [sys.executable, "-B", script, *map(str, args)],
        cwd=task,
        check=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
    )
    return result.stdout


def examples(task):
    commands = {
        "predictions": [
            "metrics.py",
            "data/test/labels.csv",
            "examples/predictions_example.csv",
        ],
        "speaker": [
            "metrics.py",
            "--speakers",
            "data/test/speaker_pairs.csv",
            "examples/speaker_scores_example.csv",
        ],
        "live": [
            "live_metrics.py",
            "examples/my_session_1_example.csv",
            "examples/my_session_2_example.csv",
        ],
        "overlap": [
            "metrics.py",
            "--overlap",
            "data/test/overlap",
            "examples/overlap_separated",
            "examples/overlap_text_example.csv",
        ],
    }
    for key, cmd in commands.items():
        result = official(task, *cmd)
        expected = (task / "examples" / f"{key}_example_output.txt").read_text(
            encoding="utf-8"
        )
        if result.strip() != expected.strip():
            raise RuntimeError(f"{key} example did not match")
        print(key, "OK")
    result = official(
        task, "metrics.py", "--tts", "tts", "examples/tts_asr_example.csv"
    )
    if "0.000" not in result or "PASS" not in result:
        raise RuntimeError(result)
    print("tts OK")


def check_ids(path, expected):
    ids = [r["id"] for r in read_rows(path)]
    if len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError(f"Missing, unexpected or duplicate IDs in {path.name}")


def score(task, out):
    out = out.resolve()
    profiles = [x for x in ("pi", "x86") if (out / f"predictions_{x}.csv").exists()]
    if len(profiles) != 1:
        raise ValueError("Use separate result directories for x86 and ARM")
    tag = profiles[0]
    pred = out / f"predictions_{tag}.csv"
    check_ids(pred, (p.stem for p in (task / "data/test/mic").glob("*.wav")))
    check_ids(out / "tts_asr.csv", prompts(task))
    runs = {
        f"metrics_{tag}.txt": [
            "metrics.py",
            "data/test/labels.csv",
            pred,
            "--json",
            out / f"metrics_{tag}.json",
        ],
        "live_metrics.txt": [
            "live_metrics.py",
            out / "my_session_1.csv",
            out / "my_session_2.csv",
        ],
        "tts_metrics.txt": ["metrics.py", "--tts", "tts", out / "tts_asr.csv"],
    }
    for filename, cmd in runs.items():
        result = official(task, *cmd)
        (out / filename).write_text(result, encoding="utf-8")
        print(result)
    log = out / "test_events.json"
    if log.is_file():
        labels = read_rows(task / "data/test/labels.csv")
        predictions = read_rows(pred)
        events = json.loads(log.read_text())
        summary = summarize_events(labels, predictions, events)
        summary["predictions_sha256"] = hashlib.sha256(pred.read_bytes()).hexdigest()
        summary["timing_groups"] = timing_groups(labels, predictions)
        summary["timing_budget"] = timing_budget(labels, predictions, events)
        save_json(out / "diagnostics.json", summary)
    return tag
