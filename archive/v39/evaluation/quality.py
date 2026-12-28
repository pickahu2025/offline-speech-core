"""Run the supplied, checksummed scorers separately from local diagnostics."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

from .data import Row, checked, csv_file, load_csv, save
from .performance import distribution

SCORER = "2bdf845b61ea55a73b40989da2f8fbbe0b1e2badb3786cbe608aea6b19da94f7"
LIVE_SCORER = "468937ae7615c0d1188c22160f96c6fbd185d2661dddfccccc6e158b3aadd487"


def execute(folder: Path, arguments: list[str], destination: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-X", "utf8", *arguments],
        cwd=folder,
        check=False,
        encoding="utf-8",
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError(f"Official scorer failed. {result.stderr.strip()}")
    destination.write_text(result.stdout, encoding="utf-8")


def official(
    task: Path, out: Path, predictions: Path, dev_rows: list[Row] | None
) -> tuple[dict, dict]:
    code = checked(task / "metrics.py", SCORER)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        (folder / "metrics.py").write_bytes(code)
        labels = folder / "labels.csv"
        if dev_rows is not None:
            csv_file(labels, list(dev_rows[0]), dev_rows)
        else:
            labels.write_bytes((task / "data/test/labels.csv").read_bytes())
        refs = load_csv(labels.read_bytes())
        rows = load_csv(predictions.read_bytes())
        if rows.keys() != refs.keys():
            raise ValueError("Incomplete prediction set")
        execute(
            folder,
            [
                "metrics.py",
                "labels.csv",
                str(predictions.resolve()),
                "--json",
                "metrics.json",
            ],
            out / "metrics.txt",
        )
        result = json.loads((folder / "metrics.json").read_bytes())
        scorer = runpy.run_path(str(folder / "metrics.py"))
    if (
        result["n_labels"] != len(rows)
        or result["n_pred"] != len(rows)
        or result["missing"]
    ):
        raise ValueError("Incomplete official evaluation")
    save(out / "metrics.json", result)
    errors = word_errors(refs, rows, scorer)
    csv_file(
        out / "errors.csv",
        ["id", "words", "errors"],
        ({"id": k, "words": n, "errors": e} for k, (n, e) in errors.items() if e),
    )
    words = sum(n for n, _ in errors.values())
    count = sum(e for _, e in errors.values())
    diagnostic: dict = {
        "words": words,
        "errors": count,
        "wer": count / words if words else None,
    }
    if result["endpoint"]["text_n"]:
        diagnostic["latency_s"] = latency(refs, rows)
    save(out / "quality.json", diagnostic)
    return result, diagnostic


def word_errors(refs: dict, rows: dict, scorer: dict) -> dict[str, tuple[int, int]]:
    scores = {}
    for key, r in refs.items():
        if r["kind"] not in ("command", "sentence"):
            continue
        truth = scorer["norm"](r["text"], r["lang"])
        if truth:
            hyp = scorer["norm"](rows[key]["text"], r["lang"])
            scores[key] = (len(truth), scorer["edits"](truth, hyp))
    return scores


def live_score(task: Path, out: Path) -> None:
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        for name, pin in [("metrics.py", SCORER), ("live_metrics.py", LIVE_SCORER)]:
            (folder / name).write_bytes(checked(task / name, pin))
        args = ["live_metrics.py"]
        for number in (1, 2):
            part = Path("live") / f"session_{number}"
            (folder / part).mkdir(parents=True)
            for name in ("reference.csv", "robot_asr.csv", "robot_log.csv"):
                (folder / part / name).write_bytes((task / part / name).read_bytes())
            args.append(str((out / f"my_session_{number}.csv").resolve()))
        execute(folder, args, out / "live_metrics.txt")


def latency(refs: dict, rows: dict) -> dict:
    values = {}
    for field in ("eos_s", "text_s"):
        delta = [
            float(rows[k][field]) - float(r["speech_end_s"])
            for k, r in refs.items()
            if r["addressed"] == "yes" and rows[k].get(field) and r["speech_end_s"]
        ]
        values[field] = distribution(delta)
    return values
