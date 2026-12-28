"""Run complete sessions on disjoint CPU sets, in source order."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .data import SESSIONS, csv_file, fingerprint


@dataclass(frozen=True)
class Job:
    config: Path
    files: list[tuple[str, Path]]
    cores: list[int]
    out: Path
    live: bool
    realtime: bool


def run(job: Job) -> tuple[dict, dict, dict]:
    os.sched_setaffinity(0, job.cores)
    from speechlab.runtime.offline import isolate

    isolate()
    import soundfile as sf

    from speechlab import SpeechEngine

    lengths = []
    expected_blocks = 0
    for _, path in job.files:
        info = sf.info(path)
        if info.frames <= 0:
            raise ValueError(f"Empty audio file {path.name}")
        lengths.append(info.frames / info.samplerate)
        expected_blocks += (info.frames + 319) // 320
    start = time.perf_counter()
    engine = SpeechEngine.from_config(job.config)
    startup = time.perf_counter() - start
    rows = {}
    traces = {}
    wall = time.perf_counter()
    cpu = time.process_time()
    for i, (key, path) in enumerate(job.files, 1):
        turns = engine.process(path, realtime=job.realtime)
        traces[key] = list(getattr(turns, "trace", engine.pipe.trace))
        if job.live:
            csv_file(
                job.out / f"my_session_{key}.csv",
                SESSIONS,
                (t.live() for t in turns if t.transcript),
            )
        else:
            row = engine.row(key, turns)
            if not job.realtime:
                row.update(eos_s="", text_s="", keyword_s="")
            rows[key] = row
        if i % 10 == 0 or i == len(job.files):
            print(
                f"CPU {job.cores}, processed {i}/{len(job.files)}",
                file=sys.stderr,
                flush=True,
            )
    cpu = time.process_time() - cpu
    wall = time.perf_counter() - wall
    stats = engine.stats()
    summary = {
        "split_sha256": fingerprint(traces),
        "affinity": sorted(os.sched_getaffinity(0)),
        "wall_s": wall,
        "cpu_s": cpu,
        "startup_s": startup,
        "peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        "audio_s": sum(lengths),
        "expected_blocks": expected_blocks,
        "tdt_calls": engine.pipe.asr.large_calls,
        "stats": stats,
    }
    return rows, traces, summary


def replay(
    args: argparse.Namespace, files: dict[str, Path], cores: int
) -> tuple[list[dict], dict, list[dict]]:
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < args.jobs * cores:
        raise ValueError(
            f"Need {args.jobs * cores} available logical CPUs. Reduce --jobs"
        )
    jobs = [
        Job(
            args.config,
            list(files.items())[i :: args.jobs],
            cpus[i * cores : (i + 1) * cores],
            args.output,
            args.command == "live",
            not args.fast,
        )
        for i in range(args.jobs)
    ]
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(run, jobs))
    rows = {}
    traces = {}
    shards = []
    for job, (output, events, stats) in zip(jobs, results, strict=True):
        expected = [k for k, _ in job.files]
        if list(events) != expected or list(output) != ([] if job.live else expected):
            raise ValueError("Missing or unpaired output")
        rows.update(output)
        traces.update(events)
        shards.append(stats)
    with (args.output / "events.jsonl").open("x", encoding="utf-8") as out:
        for key in files:
            out.write(
                json.dumps(
                    {"id": key, "events": traces[key]},
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
    return [rows[k] for k in files if k in rows], traces, shards
