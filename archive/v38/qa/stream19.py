from __future__ import annotations

import argparse
import math
import runpy
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from speechlab import pipeline
from qa import challenge18 as c
from qa import rapid18 as rapid

GRACE = 0.8
PROFILES = ("control", "neural", "linear", "mask")
MIXES = ("playback", "minus6", "minus12")


def options(models, variant):
    from run_v17 import asr_options, variant_args

    if variant not in PROFILES:
        raise ValueError("Unknown variant")
    params = ["--models", models] + asr_options(models) + variant_args(models, "both")
    if variant != "control":
        params.extend(["--enhance19", variant])
    return list(map(str, params))


def streams(task, quiet, background, side):
    def read(key):
        return c.load_pcm(task / "data/dev/mic" / (key + ".wav"))

    robot = task / "robot_dev/rec_v80.wav"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "stream.wav"
        for schedule, labels, levels in (
            (c.schedule, MIXES, c.LEVELS),
            (rapid.schedule, ("rapid",), (6,)),
        ):
            near, timeline = schedule(quiet, read)
            playback = c.bed(c.load_pcm(robot), len(near))
            for label, db in zip(labels, levels, strict=True):
                audio, gain = c.mix(near, playback, db)
                sf.write(path, audio, c.RATE, subtype="PCM_16")
                del audio
                yield label, path, timeline, gain
            del playback, near
        yield "robot_only", robot, [], 1.0
        for label, rows in [("background_only", background), ("side_talk", side)]:
            sf.write(path, c.join(rows, read), c.RATE, subtype="PCM_16")
            yield label, path, [], 1.0
        base = c.join(background, read)
        mixed, gain = c.mix(base, c.bed(c.load_pcm(robot), len(base)), 0)
        sf.write(path, mixed, c.RATE, subtype="PCM_16")
        yield "background_robot", path, [], gain


def reference_stats(path, turns, scorer, gain):
    states = ("active", "decay", "quiet")
    stats = {
        state: {
            "samples": 0,
            "segments": 0,
            "words": 0,
            "addressed_words": 0,
            "stops": 0,
        }
        for state in states
    }
    intervals = []
    tail = 0
    elapsed = 0
    for audio, n in pipeline.blocks(path):
        if float(np.mean(audio[:n, 5] ** 2)) >= 1e-5 * gain**2:
            state = "active"
            tail = 15
        elif tail:
            state = "decay"
            tail -= 1
        else:
            state = "quiet"
        stats[state]["samples"] += n
        intervals.append((elapsed / c.RATE, (elapsed + n) / c.RATE, state))
        elapsed += n
    for turn in turns:
        lengths = dict.fromkeys(states, 0.0)
        for start, end, state in intervals:
            lengths[state] += max(0.0, min(turn.end_s, end) - max(turn.start_s, start))
        if not any(lengths.values()):
            raise ValueError("Transcript outside the waveform")
        result = stats[max(lengths, key=lengths.get)]
        lang = turn.lang if turn.lang in ("ru", "en") else "ru"
        result["segments"] += int(bool(turn.transcript.strip()))
        result["words"] += len(scorer["norm"](turn.transcript, lang))
        result["addressed_words"] += len(scorer["norm"](turn.text, lang))
        result["stops"] += int(bool(c.stops(" ".join(turn.keywords))))
    for group in stats.values():
        group["duration_s"] = group.pop("samples") / c.RATE
    return stats


def capture(pipe, path):
    source = pipeline.blocks
    samples = 0
    events = []

    def observed(wav):
        nonlocal samples
        for audio, n in source(wav):
            samples += n
            yield audio, n

    def emit(message):
        if message["type"] == "interrupt" and c.stops(" ".join(message["words"])):
            events.append((samples / c.RATE, message["time"]))

    with patch.object(pipeline, "blocks", observed):
        started = time.perf_counter()
        turns = list(pipe.process(path, emit=emit))
        elapsed = time.perf_counter() - started
    if samples != sf.info(path).frames:
        raise ValueError("Expected one complete causal pass over the WAV")
    return turns, events, elapsed


def clock(events, timeline):
    targets = [
        (w, timeline[i + 1].start if i + 1 < len(timeline) else math.inf)
        for i, w in enumerate(timeline)
        if w.stop
    ]
    delays = []
    pools = {
        mode: set()
        for mode in ("time_only", "hits", "before_next_input", "before_next_issue")
    }
    for received, issued in sorted(events, key=lambda pair: pair[1]):
        if not (math.isfinite(issued) and 0 <= received <= issued + 1e-8):
            raise ValueError("Invalid interrupt timestamps")
        for mode, used in pools.items():
            for i, (w, following) in enumerate(targets):
                if i in used or not w.start <= issued <= w.end + GRACE + 1e-8:
                    continue
                if mode != "time_only" and received < w.start:
                    continue
                if mode == "before_next_input" and received >= following:
                    continue
                if mode == "before_next_issue" and issued >= following:
                    continue
                used.add(i)
                if mode == "hits":
                    delays.append(issued - w.end)
                break
    return {
        "events": len(events),
        "positives": len(targets),
        **{mode: len(pool) for mode, pool in pools.items()},
        "false": len(events) - len(delays),
        "false_before_next_issue": len(events) - len(pools["before_next_issue"]),
        "by_400ms": sum(t <= 0.4 + 1e-8 for t in delays),
        "latency_s": [round(t, 6) for t in delays],
        "input_issue_s": [[round(a, 6), round(b, 6)] for a, b in events],
    }


def measure(pipe, path, timeline, scorer, gain=1.0):
    duration = sf.info(path).frames / c.RATE
    turns, events, wall = capture(pipe, path)
    if timeline:
        stats = c.evaluate(turns, pipe.trace, timeline, duration, scorer)
        stats.update(rapid.merges(turns, timeline))
    else:
        stats = c.negative(turns, scorer)
        stats["reference"] = reference_stats(path, turns, scorer, gain)
    stats.update(
        sha256=c.digest(path),
        duration_s=duration,
        wall_s=wall,
        rtf=wall / duration,
        stop_clock=clock(events, timeline),
    )
    return stats


def run(pipe, task, models, out, variant):
    quiet, background, side = c.validation(task, models)
    if any(w["keyword"] in c.STOP and len(w["text"].split()) != 1 for w in quiet):
        raise ValueError("Word end unavailable")
    script = task / "metrics.py"
    if c.digest(script) != c.HASHES["metrics.py"]:
        raise ValueError("Unverified scorer")
    scorer = runpy.run_path(str(script))
    if pipe.scene.mode != "both" or getattr(pipe, "rescue18", "off") != "off":
        raise ValueError("Expected the v17 both profile without recovery v18")
    if pipe.enhance19 != ("off" if variant == "control" else variant):
        raise ValueError("Wrong suppression mode")
    if (pipe.enhancer is None) != (variant == "control"):
        raise ValueError("Enhancer was not set as requested")
    report = {
        "variant": variant,
        "scene": pipe.scene.mode,
        "enhance19_model": getattr(pipe.enhancer, "fingerprint", None),
        "split_sha256": c.DEV,
        "quiet_sha256": c.partition_id(quiet),
        "robot_sha256": c.digest(task / "robot_dev/rec_v80.wav"),
        "inputs": {
            "quiet": len(quiet),
            "background": len(background),
            "side": len(side),
        },
        "gaps_s": c.GAPS,
        "rapid_insertions_ms": rapid.GAPS_MS,
        "levels_db": c.LEVELS,
        "stop_grace_s": GRACE,
        "streams": {},
    }
    for label, path, timeline, gain in streams(task, quiet, background, side):
        result = measure(pipe, path, timeline, scorer, gain)
        result["gain"] = gain
        report["streams"][label] = result
        print(
            label,
            {k: v for k, v in result.items() if k not in {"items", "groups", "sha256"}},
            flush=True,
        )
        c.save_json(out, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=PROFILES, required=True)
    args = parser.parse_args()
    c.isolate()
    c.limit_cpu()
    import benchmark

    if args.variant == "control":
        from run_v17 import verify_models
    else:
        from run_v19 import verify_models

    verify_models(args.models)
    pipe = benchmark.build_pipeline(
        benchmark.parse_args(options(args.models, args.variant))
    )
    run(pipe, args.task, args.models, args.out, args.variant)


if __name__ == "__main__":
    main()
