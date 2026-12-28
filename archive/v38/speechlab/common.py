from __future__ import annotations

import csv
import json
import os
import platform
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

RATE = 16000
HOP = 320
SEC = HOP / RATE
PREDICTIONS = [
    "id",
    "text",
    "keywords",
    "keyword_s",
    "addressed",
    "lang",
    "age_group",
    "eos_s",
    "text_s",
]
SESSIONS = ["start_s", "end_s", "text"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(
            csv.DictReader(src, delimiter="\t" if path.suffix == ".tsv" else ",")
        )


def write_rows(path: Path, columns: list[str], rows: Iterable[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            out.flush()
    temporary.replace(path)


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def limit_cpu():
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])


def hardware():
    import resource

    pi = Path("/proc/device-tree/model")
    info = Path("/proc/cpuinfo")
    name = platform.processor() or platform.machine()
    if pi.exists():
        name = pi.read_text().strip("\x00")
    elif info.exists():
        name = next(
            (
                x.partition(":")[2].strip()
                for x in info.read_text().splitlines()
                if x.startswith("model name")
            ),
            name,
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "cpu": name,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "peak_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 2),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    }


def quantiles(values):
    return dict(
        zip(
            ("p50", "p90", "p99", "max"),
            np.round(np.percentile(values, [50, 90, 99, 100]), 6).tolist(),
            strict=True,
        )
    )
