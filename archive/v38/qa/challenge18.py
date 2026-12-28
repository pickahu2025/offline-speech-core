from __future__ import annotations

import argparse
import runpy
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from speechlab.breakdown import alignment
from speechlab.common import RATE, limit_cpu, save_json
from speechlab.comparison import partition_id
from speechlab.dataset import split
from speechlab.fit_language import DEV
from speechlab.offline import isolate
from speechlab.recognition import STOP, stops
from speechlab.router import digest
from speechlab.scoring import HASHES
from speechlab.splits import training_rows

GAPS = (0.4, 1.2, 0.8, 1.6)
LEVELS = (0, 6, 12)


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    text: str
    lang: str
    kind: str
    stop: bool


def validation(task, models):
    train, valid = split(
        training_rows(task / "data/dev", models / "speechocean_train.txt"), 51, 0.15
    )
    if len(train) != 1210 or len(valid) != 214 or partition_id(valid) != DEV:
        raise ValueError("Unexpected dev split")
    valid = sorted(valid, key=lambda row: row["id"])
    quiet = [
        r
        for r in valid
        if r["condition"] == "quiet" and r["kind"] in {"command", "sentence"}
    ]
    background = [r for r in valid if r["kind"] == "background_only"]
    side = [r for r in valid if r["kind"] in {"side_talk", "conversation"}]
    if (len(quiet), len(background), len(side)) != (42, 22, 21):
        raise ValueError("Unexpected dev challenge sets")
    if any(row["addressed"] != "no" or row["keyword"] for row in side + background):
        raise ValueError("Unexpected target speech in negative cases")
    return quiet, background, side


def load_pcm(path):
    with sf.SoundFile(path) as wav:
        if (wav.samplerate, wav.channels, wav.subtype) != (
            RATE,
            6,
            "PCM_16",
        ) or not len(wav):
            raise ValueError("Expected six channels of 16 kHz PCM16")
        return wav.read(dtype="float32")


def schedule(rows, read):
    parts = [np.zeros((2 * RATE, 6), "f")]
    pos = len(parts[0])
    timeline = []
    for index, row in enumerate(rows):
        audio = read(row["id"])
        if (
            audio.ndim != 2
            or audio.shape[1] != 6
            or np.max(np.abs(audio[:, 5])) > 1 / 32768
        ):
            raise ValueError("Playback in a quiet input")
        left = float(row["speech_start_s"])
        right = float(row["speech_end_s"])
        if not 0 <= left < right <= len(audio) / RATE + 0.001:
            raise ValueError("Invalid annotation")
        timeline.append(
            Window(
                pos / RATE + left,
                pos / RATE + right,
                row["text"],
                row["lang"],
                row["kind"],
                row["keyword"] in STOP,
            )
        )
        gap = (
            round(RATE * GAPS[index % len(GAPS)]) if index < len(rows) - 1 else 2 * RATE
        )
        parts.extend([audio, np.zeros((gap, 6), "f")])
        pos += len(audio) + gap
    return np.concatenate(parts), timeline


def bed(robot, count):
    signal = robot[12 * RATE :]
    fade = RATE // 20
    if robot.ndim != 2 or robot.shape[1] != 6 or len(signal) <= 2 * fade or count <= 0:
        raise ValueError("Invalid robot track")
    mask = np.linspace(0, 1, fade, dtype="f")[:, None]
    loop = signal[:-fade].copy()
    loop[:fade] = (1 - mask) * signal[-fade:] + mask * signal[:fade]
    return np.tile(loop, (1 + (count - 1) // len(loop), 1))[:count]


def mix(near, robot, attenuation):
    if (
        near.shape != robot.shape
        or near.ndim != 2
        or near.shape[1] != 6
        or not np.isfinite(attenuation)
        or attenuation < 0
    ):
        raise ValueError("Invalid mixture")
    if np.max(np.abs(near[:, 5])) > 1 / 32768:
        raise ValueError("Unexpected reference in near source")
    audio = robot.copy()
    audio[:, :5] += near[:, :5] * 10 ** (-attenuation / 20)
    gain = 1 / max(1.0, float(np.max(np.abs(audio))) / 0.999)
    audio *= gain
    return audio, gain


def overlap(start, end, window):
    return max(0.0, min(end, window.end) - max(start, window.start))


def match(start, end, timeline):
    if not timeline:
        return None
    durations = [overlap(start, end, w) for w in timeline]
    longest = max(durations)
    return durations.index(longest) if longest > 0 else None


def cause(window, events):
    candidates = []
    for event in events:
        if "branch" not in event:
            continue
        duration = overlap(event["start_s"], event["end_s"], window)
        if duration <= 0:
            continue
        reason = event.get("discarded")
        source = event.get("route", {}).get("source")
        if reason == "empty_decode" and source:
            reason += "/" + source
        candidates.append((duration, reason or "overlap_or_empty"))
    return max(candidates, key=lambda x: x[0])[1] if candidates else "no_segment"


def evaluate(turns, events, timeline, duration, scorer):
    norm = scorer["norm"]
    refs = [norm(w.text, w.lang) for w in timeline]
    words = [word for ref in refs for word in ref]
    if not words or any(not ref for ref in refs):
        raise ValueError("Missing target text")
    hypotheses = [[] for _ in timeline]
    positive = set()
    eventless = set()
    recognized = []
    extra = Counter()
    for turn in sorted(turns, key=lambda t: (t.start_s, t.end_s)):
        tokens = norm(turn.transcript, turn.lang if turn.lang in ("ru", "en") else "ru")
        recognized.extend(tokens)
        i = match(turn.start_s, turn.end_s, timeline)
        hit = bool(stops(" ".join(turn.keywords)))
        fallback = bool(stops(turn.transcript))
        if i is None:
            extra["segments"] += int(bool(tokens))
            extra["words"] += len(tokens)
            extra["stops"] += int(hit)
            extra["text_stops"] += int(fallback)
        else:
            hypotheses[i].extend(tokens)
            if hit:
                positive.add(i)
            if fallback:
                eventless.add(i)
    groups = defaultdict(Counter)
    causes = Counter()
    per_utterance = []
    expected = {i for i, w in enumerate(timeline) if w.stop}
    for i, (w, ref, hyp) in enumerate(zip(timeline, refs, hypotheses, strict=True)):
        edits = scorer["edits"](ref, hyp)
        if not hyp:
            causes[cause(w, events)] += 1
        for tag in ("all", w.kind, w.lang):
            groups[tag].update(
                n=1,
                words=len(ref),
                errors=edits,
                empty=int(not hyp),
                empty_words=len(ref) if not hyp else 0,
            )
        per_utterance.append(
            {"index": i, "errors": edits, "empty": not hyp, "stop": i in positive}
        )
    errors = scorer["edits"](words, recognized)
    substitutions, deletions, insertions = alignment(words, recognized)
    if errors != substitutions + deletions + insertions:
        raise ValueError("Error-count disagreement")
    lost = groups["all"]["empty"]
    if lost != sum(causes.values()):
        raise ValueError("Drop accounting failed")
    gap = duration - sum(w.end - w.start for w in timeline)
    return {
        "utterances": len(timeline),
        "words": len(words),
        "output_words": len(recognized),
        "errors": errors,
        "wer": errors / len(words),
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "window_errors": groups["all"]["errors"] + extra["words"],
        "window_wer": (groups["all"]["errors"] + extra["words"]) / len(words),
        "lost": lost,
        "lost_words": groups["all"]["empty_words"],
        "lost_by_reason": dict(causes),
        "groups": dict(groups),
        "pause_s": gap,
        "pause_segments": extra["segments"],
        "pause_words": extra["words"],
        "positives": len(expected),
        "hits": len(positive & expected),
        "hits_including_text": len((positive | eventless) & expected),
        "false_windows": len(positive - expected),
        "stray_keywords": extra["stops"],
        "pause_text_stops": extra["text_stops"],
        "items": per_utterance,
    }


def negative(turns, scorer):
    return {
        "transcripts": sum(bool(t.transcript.strip()) for t in turns),
        "addressed_texts": sum(bool(t.text.strip()) for t in turns),
        "words": sum(
            len(
                scorer["norm"](t.transcript, t.lang if t.lang in ("ru", "en") else "ru")
            )
            for t in turns
        ),
        "stop_events": sum(bool(stops(" ".join(t.keywords))) for t in turns),
        "stop_texts": sum(bool(stops(t.transcript)) for t in turns),
    }


def join(rows, read):
    silence = np.zeros((RATE // 2, 6), "f")
    return np.concatenate([part for row in rows for part in (read(row["id"]), silence)])


def run(pipe, task, models, out):
    quiet, background, side = validation(task, models)
    script = task / "metrics.py"
    if digest(script) != HASHES["metrics.py"]:
        raise ValueError("Unverified scorer")
    scorer = runpy.run_path(str(script))
    root = task / "robot_dev"
    robot = root / "rec_v80.wav"

    def read(key):
        return load_pcm(task / "data/dev/mic" / (key + ".wav"))

    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "split_sha256": DEV,
        "quiet_sha256": partition_id(quiet),
        "robot_sha256": digest(robot),
        "inputs": {
            "quiet": len(quiet),
            "background": len(background),
            "side": len(side),
        },
        "gaps_s": GAPS,
        "levels_db": LEVELS,
        "scene": getattr(
            pipe, "scene_mode", getattr(getattr(pipe, "scene", None), "mode", None)
        ),
        "rescue18": getattr(pipe, "rescue18", "off"),
        "rescue18_model": getattr(
            getattr(pipe, "rescue_detector", None), "fingerprint", None
        ),
        "streams": {},
    }
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp) / "stream.wav"

        def process(label, source, intervals=None):
            duration = sf.info(source).frames / RATE
            turns = pipe.process(source)
            if intervals is None:
                result = negative(turns, scorer)
            else:
                result = evaluate(turns, pipe.trace, intervals, duration, scorer)
            result.update(duration_s=duration, sha256=digest(source))
            stats["streams"][label] = result
            print(
                label,
                {
                    k: v
                    for k, v in result.items()
                    if k not in {"items", "sha256", "groups"}
                },
                flush=True,
            )

        process("robot_only", robot)
        near, timeline = schedule(quiet, read)
        playback = bed(load_pcm(robot), len(near))
        for db in LEVELS:
            audio, gain = mix(near, playback, db)
            sf.write(path, audio, RATE, subtype="PCM_16")
            del audio
            label = f"minus{db}" if db else "playback"
            process(label, path, timeline)
            stats["streams"][label]["gain"] = gain
        del near, playback
        for label, rows in [("background_only", background), ("side_talk", side)]:
            sf.write(path, join(rows, read), RATE, subtype="PCM_16")
            process(label, path)
    save_json(out, stats)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rescue18", choices=["off", "safe", "full", "echo"], default="off"
    )
    args = parser.parse_args()
    isolate()
    limit_cpu()
    import benchmark
    from run_v17 import asr_options, variant_args

    if args.rescue18 == "off":
        from run_v17 import verify_models
    else:
        from run_v18 import verify_models

    verify_models(args.models)
    options = (
        ["--models", args.models]
        + asr_options(args.models)
        + variant_args(args.models, "both")
    )
    if args.rescue18 != "off":
        options += ["--rescue18", args.rescue18]
    pipe = benchmark.build_pipeline(benchmark.parse_args(list(map(str, options))))
    run(pipe, args.task, args.models, args.out)


if __name__ == "__main__":
    main()
