from __future__ import annotations

import argparse
import gc
import runpy
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from qa import challenge18 as c

PAD = round(0.06 * c.RATE)
GAPS_MS = (0, 80, 160, 240)


def schedule(rows, read):
    pieces = [np.zeros((2 * c.RATE, 6), "f")]
    pos = len(pieces[0])
    timeline = []
    for i, row in enumerate(rows):
        audio = read(row["id"])
        left = round(float(row["speech_start_s"]) * c.RATE)
        right = round(float(row["speech_end_s"]) * c.RATE)
        if not PAD <= left < right <= len(audio) - PAD:
            raise ValueError("Invalid annotation or missing margins")
        clip = audio[left - PAD : right + PAD]
        if np.max(np.abs(clip[:, 5])) > 1 / 32768:
            raise ValueError("Unexpected playback")
        timeline.append(
            c.Window(
                (pos + PAD) / c.RATE,
                (pos + len(clip) - PAD) / c.RATE,
                row["text"],
                row["lang"],
                row["kind"],
                row["keyword"] in c.STOP,
            )
        )
        gap = (
            GAPS_MS[i % len(GAPS_MS)] * c.RATE // 1000
            if i + 1 < len(rows)
            else 2 * c.RATE
        )
        pieces.extend((clip, np.zeros((gap, 6), "f")))
        pos += len(clip) + gap
    return np.concatenate(pieces), timeline


def merges(turns, timeline):
    count = strong = ambiguous = with_text = 0
    boundaries = set()
    covered = set()
    for turn in turns:
        lengths = [c.overlap(turn.start_s, turn.end_s, w) for w in timeline]
        indices = [i for i, t in enumerate(lengths) if t > 0]
        if len(indices) > 1 and c.stops(" ".join(turn.keywords)):
            ambiguous += 1
        if not turn.transcript.strip():
            continue
        with_text += 1
        covered.update(indices)
        if len(indices) > 1:
            count += 1
            boundaries.update(indices[:-1])
        strong += int(
            sum(
                t + 1e-9 >= min(0.1, (w.end - w.start) / 2)
                for t, w in zip(lengths, timeline, strict=True)
            )
            >= 2
        )
    return {
        "text_segments": with_text,
        "multi_segments": count,
        "multi_substantial": strong,
        "joined_boundaries": len(boundaries),
        "without_text_overlap": len(timeline) - len(covered),
        "ambiguous_stop_segments": ambiguous,
    }


def measure(pipe, path, timeline, scorer):
    turns = list(pipe.process(path))
    report = c.evaluate(
        turns, pipe.trace, timeline, sf.info(path).frames / c.RATE, scorer
    )
    report.update(merges(turns, timeline))
    report["rescue18_model"] = getattr(
        getattr(pipe, "rescue_detector", None), "fingerprint", None
    )
    del report["items"]
    return report


def pipeline(models, mode):
    import benchmark
    from run_v17 import asr_options, variant_args

    args = (
        ["--models", models]
        + asr_options(models)
        + variant_args(models, "both")
        + ["--rescue18", mode]
    )
    return benchmark.build_pipeline(benchmark.parse_args(list(map(str, args))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("validation/v18/rapid.json"))
    args = parser.parse_args()
    c.isolate()
    c.limit_cpu()
    from run_v18 import verify_models

    verify_models(args.models)
    script = args.task / "metrics.py"
    if c.digest(script) != c.HASHES["metrics.py"]:
        raise ValueError("Unverified scorer")
    scorer = runpy.run_path(str(script))
    quiet, _, _ = c.validation(args.task, args.models)
    root = args.task / "data/dev/mic"
    near, timeline = schedule(quiet, lambda key: c.load_pcm(root / (key + ".wav")))
    robot = args.task / "robot_dev/rec_v80.wav"
    audio, gain = c.mix(near, c.bed(c.load_pcm(robot), len(near)), 6)
    del near
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        path = Path(temp) / "stream.wav"
        sf.write(path, audio, c.RATE, subtype="PCM_16")
        del audio
        report = {
            "scene": "both",
            "quiet_sha256": c.partition_id(quiet),
            "split_sha256": c.DEV,
            "robot_sha256": c.digest(robot),
            "sha256": c.digest(path),
            "duration_s": sf.info(path).frames / c.RATE,
            "padding_ms": 60,
            "insertions_ms": GAPS_MS,
            "attenuation_db": 6,
            "gain": gain,
            "modes": {},
        }
        for mode in ("off", "safe", "echo", "full"):
            pipe = pipeline(args.models, mode)
            if (
                pipe.rescue18 != mode
                or pipe.scene.mode != "both"
                or c.digest(path) != report["sha256"]
            ):
                raise ValueError("Unexpected profile or waveform")
            result = measure(pipe, path, timeline, scorer)
            del pipe
            gc.collect()
            report["modes"][mode] = result
            print(mode, {k: v for k, v in result.items() if k != "groups"}, flush=True)
            c.save_json(args.out, report)


if __name__ == "__main__":
    main()
