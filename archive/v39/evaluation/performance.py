"""Resource data and time distributions, outside the official scorer."""

from __future__ import annotations

import os
import platform
import subprocess
from importlib.metadata import distributions
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from speechlab.core.config import Config


def environment(config: Config, role: str, mode: str) -> dict:
    from speechlab.models import ModelRegistry

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            timeout=4,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu": cpu,
        "platform": platform.platform(),
        "available_logical_cpus": len(os.sched_getaffinity(0)),
        "threads": {
            k: os.getenv(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "dependencies": {
            dist.name: dist.version
            for dist in sorted(distributions(), key=lambda d: d.name)
        },
        "git_commit": commit,
        "hailo_device_present": any(Path("/dev").glob("hailo[0-9]*")),
        "mode": mode,
        "models": ModelRegistry(config.models).required_models(role),
    }


def distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    import numpy as np

    if not np.isfinite(values).all():
        raise ValueError("Invalid timing sample")
    pct = np.percentile(values, [50, 90, 95, 99, 100])
    return {
        "n": len(values),
        **dict(zip(("p50", "p90", "p95", "p99", "max"), pct.tolist(), strict=True)),
    }


def durations(events: list[dict], start: str, end: str) -> list[float]:
    return [
        e[end] - e[start]
        for e in events
        if e.get(start) is not None and e.get(end) is not None
    ]


def performance(
    shards: list[dict], traces: dict, endpoint: dict, realtime: bool
) -> dict:
    events = [event for segment in traces.values() for event in segment]
    wall = sum(s["wall_s"] for s in shards)
    cpu = sum(s["cpu_s"] for s in shards)
    audio = sum(s["audio_s"] for s in shards)
    if min(wall, audio) <= 0:
        raise ValueError("No audio data")
    observed = sum(s["stats"]["blocks"] for s in shards)
    expected = sum(s["expected_blocks"] for s in shards)
    if observed and observed != expected:
        raise ValueError(f"Input block mismatch. Expected {expected}, saw {observed}")
    return {
        "realtime": realtime,
        "workers": len(shards),
        "audio_s": audio,
        "worker_wall_s": wall,
        "worker_cpu_s": cpu,
        "rtf": wall / audio,
        "cores_realtime": cpu / audio,
        "cores_busy": cpu / wall,
        "max_worker_peak_mib": max(s["peak_mib"] for s in shards),
        "queue_depth_max": None,
        "expected_blocks": expected,
        "observed_blocks": observed if observed else None,
        "lost_blocks": expected - observed if observed else None,
        "tdt_calls": sum(s["tdt_calls"] for s in shards),
        "endpoint": endpoint if realtime else {},
        "input_to_text_s": distribution(durations(events, "input_s", "text_s"))
        if realtime
        else None,
        "decode_s": distribution(
            durations(events, "decode_started_s", "decode_finished_s")
        ),
        "by_route_s": {
            name: distribution(
                durations(
                    [e for e in events if e.get("route", {}).get("source") == name],
                    "decode_started_s",
                    "decode_finished_s",
                )
            )
            for name in sorted(
                {
                    e["route"]["source"]
                    for e in events
                    if e.get("route", {}).get("source")
                }
            )
        },
        "shards": shards,
    }
